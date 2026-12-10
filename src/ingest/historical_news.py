"""Multi-pillar historical news backfill (Google News RSS 2022-2026 + Reddit RSS + GPR Index)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from pathlib import Path
from urllib.parse import quote_plus

import feedparser
import requests

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db
from src.ingest.news_scraper import (
    HEADERS,
    extract_mentioned_tickers,
    load_ticker_matchers,
    parse_published_at,
    strip_html,
)

# (pillar, query)
PILLAR_QUERIES: list[tuple[str, str]] = [
    # Pillar 1: Geopolitics, War & Trade
    ("geopolitics", "India US tariff trade"),
    ("geopolitics", "Red Sea shipping Brent crude oil"),
    ("geopolitics", "Middle East conflict oil India"),
    ("geopolitics", "India defense order export"),
    # Pillar 2: Climate & Physical Shocks
    ("climate", "India monsoon El Nino agriculture"),
    ("climate", "India heatwave power coal demand"),
    ("climate", "India flood cyclone damage"),
    # Pillar 3: Macro, Monetary & Commodities
    ("macro", "RBI repo rate monetary policy"),
    ("macro", "US Fed rate hike India FII"),
    ("macro", "India CPI inflation RBI"),
    ("macro", "India gold silver price import duty"),
    # Pillar 4: Industrial Policy & Corporate Catalysts + Portfolio Holdings
    ("policy_corporate", "India PLI semiconductor FAB approval"),
    ("policy_corporate", "SEBI corporate governance order"),
    ("policy_corporate", "Canara Bank CANBK share"),
    ("policy_corporate", "Tata Steel share NSE"),
    ("policy_corporate", "IRFC railway share NSE"),
    ("policy_corporate", "Yes Bank share NSE"),
    ("policy_corporate", "Reliance Power RPOWER share"),
    ("policy_corporate", "Tejas Networks TEJASNET share"),
    ("policy_corporate", "Zee Entertainment ZEEL share"),
    ("policy_corporate", "GVK Power GVKPIL share"),
    ("policy_corporate", "Vedanta Aluminium VAML"),
    # Pillar 5: Crowd & Market Sentiment
    ("sentiment", "NSE volume shockers rally India"),
    ("sentiment", "India retail investors stock market"),
]

REDDIT_RSS: dict[str, str] = {
    "Reddit_IndianStockMarket": "https://www.reddit.com/r/IndianStockMarket/new/.rss",
    "Reddit_IndiaInvestments": "https://www.reddit.com/r/IndiaInvestments/new/.rss",
}

# Half-year date windows from 2022-01-01 through 2026-12-10
DATE_WINDOWS: list[tuple[str, str]] = [
    ("2022-01-01", "2022-07-01"),
    ("2022-07-01", "2023-01-01"),
    ("2023-01-01", "2023-07-01"),
    ("2023-07-01", "2024-01-01"),
    ("2024-01-01", "2024-07-01"),
    ("2024-07-01", "2025-01-01"),
    ("2025-01-01", "2025-07-01"),
    ("2025-07-01", "2026-01-01"),
    ("2026-01-01", "2026-07-01"),
    ("2026-07-01", "2026-12-10"),
]


def backfill_google_news_pillars(
    db_path: Path = DEFAULT_DB_PATH,
    sleep_sec: float = 0.15,
) -> dict[str, object]:
    """Fetch multi-pillar historical headlines via Google News RSS date-windowed queries."""
    init_db(db_path)
    matchers = load_ticker_matchers(db_path)

    insert_sql = """
    INSERT OR IGNORE INTO events_log (
        published_at, pillar, source, headline, summary, url, url_hash, tickers_mentioned, raw_tags
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """

    total_fetched = 0
    total_inserted = 0
    per_pillar_inserted: dict[str, int] = {}
    errors = 0

    with get_connection(db_path) as conn:
        for pillar, query in PILLAR_QUERIES:
            pillar_added = 0
            for start_d, end_d in DATE_WINDOWS:
                full_q = f"{query} after:{start_d} before:{end_d}"
                url = (
                    "https://news.google.com/rss/search"
                    f"?q={quote_plus(full_q)}&hl=en-IN&gl=IN&ceid=IN:en"
                )
                try:
                    resp = requests.get(url, headers=HEADERS, timeout=15)
                    resp.raise_for_status()
                    parsed = feedparser.parse(resp.content)
                except Exception:
                    errors += 1
                    continue

                entries = parsed.get("entries", [])
                total_fetched += len(entries)
                rows = []
                for entry in entries:
                    headline = strip_html(entry.get("title", ""), max_len=300)
                    if not headline:
                        continue
                    link = (entry.get("link") or "").strip()
                    hash_input = link if link else f"gnews:{pillar}:{headline}"
                    url_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
                    summary = strip_html(
                        entry.get("summary") or entry.get("description") or "",
                        max_len=500,
                    )
                    published_at = parse_published_at(entry)
                    source_obj = entry.get("source")
                    src_name = (
                        f"GNews:{source_obj.get('title')}"
                        if isinstance(source_obj, dict) and source_obj.get("title")
                        else "GoogleNews_IN"
                    )
                    mentioned = extract_mentioned_tickers(f"{headline} {summary}", matchers)
                    rows.append(
                        (
                            published_at,
                            pillar,
                            src_name,
                            headline,
                            summary,
                            link,
                            url_hash,
                            json.dumps(mentioned),
                            json.dumps([query]),
                        )
                    )

                if rows:
                    before = conn.total_changes
                    conn.executemany(insert_sql, rows)
                    added = conn.total_changes - before
                    total_inserted += added
                    pillar_added += added

                if sleep_sec > 0:
                    time.sleep(sleep_sec)

            per_pillar_inserted[pillar] = per_pillar_inserted.get(pillar, 0) + pillar_added
            print(f"  [{pillar}] '{query}' -> +{pillar_added} new")

        # Also ingest Reddit RSS (Pillar 5: Crowd & Market Sentiment)
        reddit_added = 0
        for src_name, feed_url in REDDIT_RSS.items():
            try:
                resp = requests.get(
                    feed_url,
                    headers={"User-Agent": "predictor-research-bot/1.0"},
                    timeout=15,
                )
                resp.raise_for_status()
                parsed = feedparser.parse(resp.content)
                rows = []
                for entry in parsed.get("entries", []):
                    headline = strip_html(entry.get("title", ""), max_len=300)
                    if not headline:
                        continue
                    link = (entry.get("link") or "").strip()
                    url_hash = hashlib.sha256((link or headline).encode("utf-8")).hexdigest()
                    summary = strip_html(entry.get("summary") or "", max_len=500)
                    published_at = parse_published_at(entry)
                    mentioned = extract_mentioned_tickers(f"{headline} {summary}", matchers)
                    rows.append(
                        (
                            published_at,
                            "sentiment",
                            src_name,
                            headline,
                            summary,
                            link,
                            url_hash,
                            json.dumps(mentioned),
                            json.dumps(["reddit"]),
                        )
                    )
                if rows:
                    before = conn.total_changes
                    conn.executemany(insert_sql, rows)
                    added = conn.total_changes - before
                    reddit_added += added
                    total_inserted += added
            except Exception:
                errors += 1

        per_pillar_inserted["sentiment"] = per_pillar_inserted.get("sentiment", 0) + reddit_added

    return {
        "total_fetched": total_fetched,
        "total_inserted": total_inserted,
        "per_pillar_inserted": per_pillar_inserted,
        "errors": errors,
    }


if __name__ == "__main__":
    print(f"Starting multi-pillar historical news backfill (up to {date.today().isoformat()})...")
    stats = backfill_google_news_pillars()
    print("\nBackfill summary:", stats)
