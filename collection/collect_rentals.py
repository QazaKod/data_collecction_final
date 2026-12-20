"""Polite multi-platform rental listing collector for Kazakhstan university cities.

Method 2 (Web Scraping across 3 independent real-estate platforms):
  1. nedvizhka.kz (__NUXT_DATA__ structured payload)
  2. etagi.com (almaty / astana / shymkent / karaganda embedded JSON state)
  3. kn.kz (HTML listing cards parsed via BeautifulSoup)

Ethics & Legal Compliance:
  - Audits and logs robots.txt before scraping.
  - Never attempts to bypass WAF/anti-bot blocks (e.g. krisha.kz HTTP 468).
  - Enforces >= 1.05 seconds delay between HTTP requests.
  - Identifies itself with a clear academic User-Agent.
  - Saves untouched raw data to data/raw/ before any PII removal or cleaning.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
USER_AGENT = "SDU-INF304-StudentHousingResearch/1.0 (academic project; student 240103057)"
REQUEST_DELAY_SEC = 1.05


def get_session() -> requests.Session:
    """Create a configured requests Session with polite academic User-Agent."""
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
        }
    )
    return s


def audit_robots(session: requests.Session) -> list[dict[str, Any]]:
    """Fetch and log robots.txt status and preview for each target platform."""
    targets = [
        ("nedvizhka.kz", "https://nedvizhka.kz/robots.txt"),
        ("etagi.com", "https://almaty.etagi.com/robots.txt"),
        ("kn.kz", "https://www.kn.kz/robots.txt"),
    ]
    records: list[dict[str, Any]] = []
    for name, url in targets:
        try:
            resp = session.get(url, timeout=12)
            records.append(
                {
                    "platform": name,
                    "robots_url": url,
                    "status_code": resp.status_code,
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                    "snippet": "\n".join(resp.text.splitlines()[:35]),
                }
            )
        except Exception as exc:
            records.append(
                {
                    "platform": name,
                    "robots_url": url,
                    "status_code": None,
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                    "error": str(exc),
                }
            )
        time.sleep(REQUEST_DELAY_SEC)
    return records


def _resolve_nuxt_value(arr: list[Any], idx: Any, depth: int = 0) -> Any:
    """Dereference Nuxt 3 __NUXT_DATA__ payload pointers safely.

    In Nuxt 3 serialized arrays, integer -1 encodes null/None rather than
    Python's negative last-element index.
    """
    if depth > 4:
        return idx
    if isinstance(idx, int):
        if idx < 0 or idx >= len(arr):
            return None
        val = arr[idx]
        if isinstance(val, list):
            if (
                len(val) == 2
                and isinstance(val[0], str)
                and val[0] in ("ShallowReactive", "Reactive", "Ref", "EmptyRef", "Set")
            ):
                return _resolve_nuxt_value(arr, val[1], depth + 1)
            return [_resolve_nuxt_value(arr, x, depth + 1) for x in val[:10]]
        if isinstance(val, dict):
            return {k: _resolve_nuxt_value(arr, v, depth + 1) for k, v in val.items()}
        return val
    return idx


def parse_nedvizhka_page(html: str) -> list[dict[str, Any]]:
    """Extract raw rental records from nedvizhka.kz __NUXT_DATA__ script."""
    soup = BeautifulSoup(html, "html.parser")
    script = soup.find("script", id="__NUXT_DATA__")
    if not script or not script.string:
        return []
    arr = json.loads(script.string)
    post_dicts = [
        x
        for x in arr
        if isinstance(x, dict) and "full_title" in x and "price" in x and "code" in x
    ]
    scraped_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    for raw_d in post_dicts:
        item = {k: _resolve_nuxt_value(arr, v, depth=1) for k, v in raw_d.items()}
        city_obj = item.get("city") if isinstance(item.get("city"), dict) else {}
        region_obj = item.get("region") if isinstance(item.get("region"), dict) else {}
        rent_obj = item.get("dict_rent_type") if isinstance(item.get("dict_rent_type"), dict) else {}
        profile_obj = item.get("profile") if isinstance(item.get("profile"), dict) else {}
        code = item.get("code")
        rows.append(
            {
                "source": "nedvizhka.kz",
                "external_id": str(item.get("id") or code or ""),
                "url": f"https://nedvizhka.kz/post/{str(code).lower()}" if code else None,
                "full_title": item.get("full_title"),
                "full_address": item.get("full_address"),
                "city_raw": city_obj.get("name"),
                "district_raw": region_obj.get("name"),
                "price_raw": item.get("price"),
                "rooms_raw": item.get("rooms"),
                "area_raw": item.get("total_area"),
                "floor_raw": item.get("floor"),
                "floors_raw": item.get("floors"),
                "year_raw": item.get("year"),
                "lat": item.get("lat"),
                "lon": item.get("lon"),
                "full_params": item.get("full_params"),
                "rent_type_raw": rent_obj.get("title"),
                "publish_day_raw": item.get("publishDay"),
                "views_raw": item.get("views"),
                "seller_type_raw": profile_obj.get("type"),
                "raw_seller_name": profile_obj.get("name"),
                "photos_count": item.get("imageCount"),
                "scraped_at": scraped_at,
            }
        )
    return rows


def scrape_nedvizhka(session: requests.Session, demo: bool = False) -> list[dict[str, Any]]:
    """Scrape Almaty and Kazakhstan-wide rental pages from nedvizhka.kz."""
    feeds = [
        ("almaty", "https://nedvizhka.kz/posts/kvartiry-arenda/almaty?page={}", 1 if demo else 16),
    ]
    if not demo:
        feeds.append(("all_kz", "https://nedvizhka.kz/posts/kvartiry-arenda?page={}", 70))

    all_rows: list[dict[str, Any]] = []
    for feed_name, tmpl, max_pages in feeds:
        print(f"[nedvizhka.kz:{feed_name}] Scraping up to {max_pages} pages...")
        seen_signatures: set[tuple[str, ...]] = set()
        for page in range(1, max_pages + 1):
            url = tmpl.format(page)
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code != 200:
                    print(f"  page {page}: HTTP {resp.status_code} -> stopping feed")
                    break
                page_rows = parse_nedvizhka_page(resp.text)
                if not page_rows:
                    print(f"  page {page}: 0 rows -> stopping feed")
                    break
                sig = tuple(r["external_id"] for r in page_rows)
                if sig in seen_signatures:
                    print(f"  page {page}: repeated page content -> stopping feed")
                    break
                seen_signatures.add(sig)
                all_rows.extend(page_rows)
                if page == 1 or page % 10 == 0 or page == max_pages:
                    print(f"  page {page:02d}: +{len(page_rows)} rows (total={len(all_rows)})")
            except Exception as exc:
                print(f"  page {page}: error {exc} -> stopping feed")
                break
            # kn.kz robots.txt specifies Crawl-delay: 2 for User-Agent: *
            time.sleep(max(REQUEST_DELAY_SEC, 2.05))
    return all_rows


def parse_etagi_page(html: str, base_url: str, fallback_city: str) -> list[dict[str, Any]]:
    """Extract rental objects from Etagi's embedded `var data={...};` JSON."""
    soup = BeautifulSoup(html, "html.parser")
    data_obj: dict[str, Any] | None = None
    for sc in soup.find_all("script"):
        txt = (sc.string or "").strip()
        if txt.startswith("var data="):
            json_str = txt[len("var data="):].rstrip(";")
            data_obj = json.loads(json_str)
            break
    if not data_obj:
        return []
    rents = data_obj.get("lists", {}).get("rents", []) or []
    scraped_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    for item in rents:
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        media = item.get("media") if isinstance(item.get("media"), dict) else {}
        obj_id = item.get("object_id") or item.get("_object_id")
        rows.append(
            {
                "source": "etagi.com",
                "external_id": str(obj_id or ""),
                "url": f"{base_url}/realty_rent/{obj_id}/" if obj_id else None,
                "price_raw": item.get("price"),
                "rooms_raw": item.get("rooms"),
                "area_raw": item.get("square"),
                "floor_raw": item.get("floor"),
                "floors_raw": item.get("floors"),
                "lat": item.get("la"),
                "lon": item.get("lo"),
                "city_raw": meta.get("city") or fallback_city,
                "district_raw": meta.get("district") or item.get("districttr"),
                "street_raw": meta.get("street") or item.get("streettr"),
                "house_num_raw": item.get("house_num"),
                "for_students": item.get("for_students"),
                "animals_allowed": item.get("animals_allowed"),
                "without_furniture": item.get("without_furniture"),
                "utility_bill_paid_by_renter": item.get("utility_bill_paid_by_renter"),
                "deposit": item.get("deposit"),
                "studio": item.get("studio"),
                "photos_count": media.get("photos"),
                "scraped_at": scraped_at,
            }
        )
    return rows


def scrape_etagi(session: requests.Session, demo: bool = False) -> list[dict[str, Any]]:
    """Scrape rental listings across Etagi city subdomains."""
    cities = [
        ("Алматы", "https://almaty.etagi.com", 1 if demo else 14),
    ]
    if not demo:
        cities.extend(
            [
                ("Астана", "https://astana.etagi.com", 6),
                ("Шымкент", "https://shymkent.etagi.com", 3),
                ("Караганда", "https://karaganda.etagi.com", 3),
            ]
        )

    all_rows: list[dict[str, Any]] = []
    for city_name, base_url, max_pages in cities:
        print(f"[etagi.com:{city_name}] Scraping up to {max_pages} pages...")
        seen_ids: set[str] = set()
        for page in range(1, max_pages + 1):
            url = f"{base_url}/realty_rent/?page={page}"
            try:
                resp = session.get(url, timeout=7 if demo else 15)
                if resp.status_code != 200:
                    print(f"  page {page}: HTTP {resp.status_code} -> stopping city")
                    break
                page_rows = parse_etagi_page(resp.text, base_url, city_name)
                if not page_rows:
                    print(f"  page {page}: 0 rows -> stopping city")
                    break
                new_rows = [r for r in page_rows if r["external_id"] not in seen_ids]
                if not new_rows:
                    print(f"  page {page}: all IDs already seen -> stopping city")
                    break
                for r in new_rows:
                    seen_ids.add(r["external_id"])
                all_rows.extend(page_rows)
                print(f"  page {page:02d}: +{len(page_rows)} rows (city unique={len(seen_ids)})")
            except Exception as exc:
                print(f"  page {page}: error {exc} -> stopping city")
                break
            # kn.kz robots.txt specifies Crawl-delay: 2 for User-Agent: *
            time.sleep(max(REQUEST_DELAY_SEC, 2.05))
    return all_rows


def parse_kn_page(html: str, city_name: str) -> list[dict[str, Any]]:
    """Parse listing cards from kn.kz HTML pages."""
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select("div[data-object-id]")
    scraped_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    for card in cards:
        obj_id = card.get("data-object-id", "")
        text = card.get_text(" | ", strip=True)
        lines = [ln.strip() for ln in card.get_text("\n").splitlines() if ln.strip()]
        title_el = card.select_one("a[title]")
        title_raw = title_el.get("title", "").strip() if title_el else ""
        if not title_raw and len(lines) >= 2:
            title_raw = lines[1]

        price_m = re.search(r"([\d\s\xa0]{4,})\s*₸", text)
        area_m = re.search(r"(\d+(?:[.,]\d+)?)\s*м²", text)
        floor_m = re.search(r"(\d+\s*/\s*\d+)\s*\|\s*этаж", text)
        date_m = re.search(r"\b(\d{2}\.\d{2}\.\d{2})\b", text)
        phone_m = re.search(r"(\+7[\d\s\.\-]+)", text)
        complex_el = card.select_one("a[href*='/zhilye-kompleksy/']")

        seller_type = None
        for tag in ("Частное лицо", "Риелтор", "Агентство", "Компания"):
            if tag in text:
                seller_type = tag
                break

        rows.append(
            {
                "source": "kn.kz",
                "external_id": str(obj_id),
                "url": f"https://www.kn.kz/card/{obj_id}" if obj_id else None,
                "title_raw": title_raw,
                "address_raw": title_raw,
                "price_raw": price_m.group(1) if price_m else None,
                "area_raw": area_m.group(1).replace(",", ".") if area_m else None,
                "floor_info_raw": floor_m.group(1).replace(" ", "") if floor_m else None,
                "complex_raw": complex_el.get_text(strip=True) if complex_el else None,
                "description_raw": text[:500],
                "seller_type_raw": seller_type,
                "phone_fragment_raw": phone_m.group(1).strip() if phone_m else None,
                "publish_date_raw": date_m.group(1) if date_m else None,
                "city_raw": city_name,
                "scraped_at": scraped_at,
            }
        )
    return rows


def scrape_kn(session: requests.Session, demo: bool = False) -> list[dict[str, Any]]:
    """Scrape long-term apartment rentals from kn.kz."""
    feeds = [
        ("Алматы", "https://www.kn.kz/almaty/arenda-kvartir?page={}", 1 if demo else 4),
    ]
    if not demo:
        feeds.extend(
            [
                ("Астана", "https://www.kn.kz/astana/arenda-kvartir?page={}", 5),
                ("Караганда", "https://www.kn.kz/karaganda/arenda-kvartir?page={}", 2),
            ]
        )

    all_rows: list[dict[str, Any]] = []
    for city_name, tmpl, max_pages in feeds:
        print(f"[kn.kz:{city_name}] Scraping up to {max_pages} pages...")
        seen_ids: set[str] = set()
        for page in range(1, max_pages + 1):
            url = tmpl.format(page)
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code != 200:
                    print(f"  page {page}: HTTP {resp.status_code} -> stopping")
                    break
                page_rows = parse_kn_page(resp.text, city_name)
                if not page_rows:
                    print(f"  page {page}: 0 cards -> stopping")
                    break
                new_rows = [r for r in page_rows if r["external_id"] not in seen_ids]
                if not new_rows:
                    print(f"  page {page}: repeated cards -> stopping")
                    break
                for r in new_rows:
                    seen_ids.add(r["external_id"])
                all_rows.extend(page_rows)
                print(f"  page {page:02d}: +{len(page_rows)} rows (city unique={len(seen_ids)})")
            except Exception as exc:
                print(f"  page {page}: error {exc} -> stopping")
                break
            # kn.kz robots.txt specifies Crawl-delay: 2 for User-Agent: *
            time.sleep(max(REQUEST_DELAY_SEC, 2.05))
    return all_rows


def main(demo: bool = False, append: bool = False, skip_robots: bool = False) -> None:
    """Run polite multi-platform scraping and save raw CSVs + live feed IDs."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = get_session()

    if not demo and not skip_robots:
        robots_log = audit_robots(session)
        with open(RAW_DIR / "robots_audit.json", "w", encoding="utf-8") as f:
            json.dump(robots_log, f, ensure_ascii=False, indent=2)
        print(f"Saved robots.txt audit for {len(robots_log)} platforms.")

    ned_rows = scrape_nedvizhka(session, demo=demo)
    etagi_rows = scrape_etagi(session, demo=demo)
    kn_rows = scrape_kn(session, demo=demo)

    if demo:
        demo_frames = []
        if ned_rows:
            demo_frames.append(
                pd.DataFrame(ned_rows)[["source", "external_id", "city_raw", "price_raw", "rooms_raw", "area_raw"]].assign(
                    title=lambda d: [r.get("full_title") for r in ned_rows]
                )
            )
        if etagi_rows:
            demo_frames.append(
                pd.DataFrame(etagi_rows)[["source", "external_id", "city_raw", "price_raw", "rooms_raw", "area_raw"]].assign(
                    title=lambda d: [f"{r.get('rooms_raw')}-комн, {r.get('street_raw') or ''}" for r in etagi_rows]
                )
            )
        if kn_rows:
            demo_frames.append(
                pd.DataFrame(kn_rows)[["source", "external_id", "city_raw", "price_raw", "area_raw"]].assign(
                    rooms_raw=None, title=lambda d: [r.get("title_raw") for r in kn_rows]
                )
            )
        demo_path = RAW_DIR / "demo_sample.csv"
        if demo_frames:
            demo_df = pd.concat(demo_frames, ignore_index=True)
            demo_df.to_csv(demo_path, index=False, encoding="utf-8-sig")
            print("\n=== DEMO SUMMARY (1 page per platform, Almaty) ===")
            print(demo_df.groupby("source", dropna=False).size().rename("rows_collected"))
            print(f"Saved demo sample ({len(demo_df)} rows) to {demo_path}")
        else:
            print("\n[Demo warning] Live network unreachable; skipping overwrite of cached demo_sample.csv.")
        return

    # Save live feed IDs for zero-request active/removed reconciliation in check_listing_status.py
    feed_payload = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "platforms": {
            "nedvizhka.kz": sorted({str(r["external_id"]) for r in ned_rows if r.get("external_id")}),
            "etagi.com": sorted({str(r["external_id"]) for r in etagi_rows if r.get("external_id")}),
            "kn.kz": sorted({str(r["external_id"]) for r in kn_rows if r.get("external_id")}),
        },
    }
    (RAW_DIR / "latest_feed_ids.json").write_text(
        json.dumps(feed_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for fname, rows in [
        ("raw_nedvizhka.csv", ned_rows),
        ("raw_etagi.csv", etagi_rows),
        ("raw_kn.csv", kn_rows),
    ]:
        fpath = RAW_DIR / fname
        if rows:
            new_df = pd.DataFrame(rows)
            if append and fpath.exists():
                old_df = pd.read_csv(fpath)
                old_ids = set(old_df["external_id"].astype(str))
                only_new = new_df[~new_df["external_id"].astype(str).isin(old_ids)]
                pd.concat([old_df, only_new], ignore_index=True).to_csv(fpath, index=False, encoding="utf-8-sig")
                print(f"  [append] {fname}: +{len(only_new):,} new unique rows (total={len(old_df) + len(only_new):,})")
            else:
                new_df.to_csv(fpath, index=False, encoding="utf-8-sig")
        else:
            print(f"  [Warning] 0 rows collected for {fname}; keeping previous cached file untouched.")

    print("\n=== FULL COLLECTION COMPLETE ===")
    print(f"  nedvizhka.kz : {len(ned_rows):,} raw rows -> raw_nedvizhka.csv")
    print(f"  etagi.com    : {len(etagi_rows):,} raw rows -> raw_etagi.csv")
    print(f"  kn.kz        : {len(kn_rows):,} raw rows -> raw_kn.csv")
    print(f"  TOTAL FETCHED: {len(ned_rows) + len(etagi_rows) + len(kn_rows):,} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape Kazakhstan rental listings politely across 3 platforms.")
    parser.add_argument("--demo", action="store_true", help="Live defence demo: scrape 1 Almaty page per site without overwriting raw files.")
    parser.add_argument("--append", action="store_true", help="Append only new unique external_ids to existing raw_*.csv files.")
    parser.add_argument("--skip-robots", action="store_true", help="Skip re-fetching robots.txt (use previously audited crawl delays).")
    args = parser.parse_args()
    main(demo=args.demo, append=args.append, skip_robots=args.skip_robots)
