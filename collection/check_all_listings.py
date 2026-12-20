"""Check ALL listings in SQLite `clean_listings` for active / removed status.

Features:
  - Resumable: skips listings already checked (unless --recheck-all is passed).
  - Auto-checkpoints every N URLs (default 25) to data/clean/listing_status.csv
    and SQLite `listing_status`, so Ctrl+C never loses progress.
  - Per-platform circuit breaker: if a platform hits consecutive timeouts/errors
    (e.g. etagi.com unreachable), stops checking that platform cleanly instead of
    hanging on hundreds of timeouts.
  - Polite delays: >= 2.05s for kn.kz (Crawl-delay: 2), >= 1.05s for others.

Usage:
  python collection/check_all_listings.py
  python collection/check_all_listings.py --recheck-all
  python collection/check_all_listings.py --sources nedvizhka.kz kn.kz
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_listing_status as cls  # noqa: E402


def run_full_check(
    recheck_all: bool = False,
    sources: list[str] | None = None,
    checkpoint_every: int = 25,
    max_consecutive_errors: int = 5,
) -> None:
    df = cls.load_status_table()

    # Optional feed reconciliation first (zero extra HTTP requests)
    df = cls.reconcile_from_feed(df)

    if recheck_all:
        mask = pd.Series(True, index=df.index)
    else:
        mask = df["status"].isin(["unchecked", "not_in_feed", "check_failed"])

    if sources:
        mask &= df["source"].isin(sources)

    todo = df.loc[mask].copy()
    if todo.empty:
        print("All matching listings have already been checked! Use --recheck-all to re-verify.")
        cls.save_status(df)
        return

    # Group by platform so circuit breaker works cleanly per site
    session = requests.Session()
    session.headers.update({"User-Agent": cls.USER_AGENT, "Accept-Language": "ru-RU,ru;q=0.9"})

    total = len(todo)
    done = 0
    started = time.time()
    stats: dict[str, dict[str, int]] = {}
    consec_err: dict[str, int] = {}
    skipped_platforms: set[str] = set()

    print(f"Starting polite full liveness check for {total:,} listings (checkpoint every {checkpoint_every})...")
    try:
        for idx, row in todo.iterrows():
            src = str(row["source"])
            if src in skipped_platforms:
                continue

            url = str(row["url"])
            status, code = cls.check_single_url(session, src, url)
            now_iso = datetime.now(timezone.utc).isoformat()

            stats.setdefault(src, {"active": 0, "removed": 0, "check_failed": 0})
            stats[src][status] = stats[src].get(status, 0) + 1

            df.loc[idx, "status"] = status
            df.loc[idx, "http_code"] = code
            df.loc[idx, "last_checked_at"] = now_iso
            if status == "active":
                df.loc[idx, "last_seen_at"] = now_iso
                df.loc[idx, "removed_detected_at"] = None
                consec_err[src] = 0
            elif status == "removed":
                if pd.isna(df.loc[idx, "removed_detected_at"]):
                    df.loc[idx, "removed_detected_at"] = now_iso
                consec_err[src] = 0
            else:
                consec_err[src] = consec_err.get(src, 0) + 1
                if consec_err[src] >= max_consecutive_errors:
                    print(
                        f"  [circuit-breaker] {src}: {max_consecutive_errors} consecutive timeouts/errors -> "
                        "skipping remaining URLs on this platform for now."
                    )
                    skipped_platforms.add(src)

            done += 1
            if done % checkpoint_every == 0:
                elapsed = time.time() - started
                rate = done / max(elapsed, 0.1)
                rem_min = max(0.0, (total - done) / max(rate, 0.01) / 60.0)
                print(f"  [{done:,}/{total:,}] progress checkpoint | stats={stats} | ETA ~{rem_min:.1f} min")
                cls.save_status(df)

            time.sleep(2.05 if src == "kn.kz" else 1.05)
    except KeyboardInterrupt:
        print("\nInterrupted by user — saving checkpoint before exit...")
    finally:
        cls.save_status(df)
        print("\n=== FULL LIVENESS CHECK SUMMARY ===")
        for src, sc in stats.items():
            print(f"  {src:14s}: active={sc['active']:,} | removed={sc['removed']:,} | failed={sc['check_failed']:,}")
        if skipped_platforms:
            print(f"  Skipped due to repeated timeouts: {sorted(skipped_platforms)}")
        print("\nOverall database status breakdown:")
        print(df.groupby(["source", "status"]).size().unstack(fill_value=0).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Politely check ALL listings in SQLite for active/removed status.")
    parser.add_argument("--recheck-all", action="store_true", help="Re-check even already verified listings.")
    parser.add_argument("--sources", nargs="*", default=None, help="Optional filter, e.g. --sources nedvizhka.kz kn.kz")
    parser.add_argument("--checkpoint-every", type=int, default=25, help="Auto-save interval (default: 25).")
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=5,
        help="Circuit breaker: skip a platform after N consecutive timeouts/errors (default: 5).",
    )
    args = parser.parse_args()
    run_full_check(
        recheck_all=args.recheck_all,
        sources=args.sources,
        checkpoint_every=args.checkpoint_every,
        max_consecutive_errors=args.max_consecutive_errors,
    )


if __name__ == "__main__":
    main()
