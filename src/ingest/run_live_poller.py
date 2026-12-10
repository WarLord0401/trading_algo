"""Live 15-minute RSS news poller (run continuously or with --once for Task Scheduler)."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from src.ingest.news_scraper import scrape_rss_feeds


def run_once() -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = scrape_rss_feeds()
    print(
        f"[{now_str}] fetched={result['total_fetched']} inserted={result['total_inserted']} "
        f"errors={len(result['errors'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Poll financial RSS feeds every N minutes.")
    parser.add_argument("--interval-min", type=int, default=15, help="Polling interval in minutes (default: 15)")
    parser.add_argument("--once", action="store_true", help="Run once and exit (for Task Scheduler)")
    args = parser.parse_args()

    if args.once:
        run_once()
        return

    print(f"Starting live RSS poller every {args.interval_min} minutes. Press Ctrl+C to stop.")
    try:
        while True:
            run_once()
            time.sleep(args.interval_min * 60)
    except KeyboardInterrupt:
        print("Poller stopped.")


if __name__ == "__main__":
    main()
