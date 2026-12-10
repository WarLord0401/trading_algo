"""Phase 1E: Scrape Indian financial RSS feeds into events_log with HTML stripping and deduplication."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import requests
from bs4 import BeautifulSoup

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db

RSS_FEEDS: dict[str, str] = {
    "ET_Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "ET_Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Moneycontrol_Latest": "https://www.moneycontrol.com/rss/latestnews.xml",
    "Moneycontrol_Markets": "https://www.moneycontrol.com/rss/marketreports.xml",
    "Livemint_Markets": "https://www.livemint.com/rss/markets",
    "BusinessStandard_Markets": "https://www.business-standard.com/rss/markets-106.rss",
    "RBI_Press": "https://www.rbi.org.in/pressreleases_rss.xml",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}

# Common corporate suffixes to strip when building company-name matchers
_CORP_SUFFIX_RE = re.compile(
    r"\b(limited|ltd|india|industries|enterprises|corporation|corp|company|co|private|pvt)\b\.?",
    re.IGNORECASE,
)


def strip_html(raw_text: str | None, max_len: int = 500) -> str:
    """Strip HTML tags and collapse whitespace, truncating to max_len chars."""
    if not raw_text:
        return ""
    soup = BeautifulSoup(raw_text, "lxml")
    cleaned = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def parse_published_at(entry: dict) -> str:
    """Convert RSS published/updated timestamp to ISO-8601 UTC string."""
    raw_dt = entry.get("published") or entry.get("updated") or ""
    if raw_dt:
        try:
            dt = parsedate_to_datetime(raw_dt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError):
            pass
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_ticker_matchers(db_path: Path) -> list[tuple[str, re.Pattern[str]]]:
    """Build regex matchers for active instruments (ticker >= 4 chars or company stem)."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT ticker, company_name FROM instruments WHERE is_active = 1;"
        ).fetchall()

    matchers: list[tuple[str, re.Pattern[str]]] = []
    for r in rows:
        ticker = r["ticker"]
        company = r["company_name"] or ""
        stem = _CORP_SUFFIX_RE.sub("", company).strip(" .,&-")
        stem = re.sub(r"\s+", " ", stem)

        terms: list[str] = []
        if len(ticker) >= 4 and ticker.isalpha():
            terms.append(re.escape(ticker))
        if len(stem) >= 5:
            terms.append(re.escape(stem))

        if terms:
            pattern = re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.IGNORECASE)
            matchers.append((ticker, pattern))
    return matchers


def extract_mentioned_tickers(
    text: str, matchers: list[tuple[str, re.Pattern[str]]]
) -> list[str]:
    """Return sorted unique tickers mentioned in text."""
    found = [ticker for ticker, pat in matchers if pat.search(text)]
    return sorted(set(found))


def scrape_rss_feeds(db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Fetch configured RSS feeds and insert new headlines into events_log."""
    init_db(db_path)
    matchers = load_ticker_matchers(db_path)

    insert_sql = """
    INSERT OR IGNORE INTO events_log (
        published_at, source, headline, summary, url, url_hash, tickers_mentioned, raw_tags
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """

    total_fetched = 0
    total_inserted = 0
    per_source: dict[str, int] = {}
    errors: dict[str, str] = {}

    with get_connection(db_path) as conn:
        for source_name, feed_url in RSS_FEEDS.items():
            try:
                resp = requests.get(feed_url, headers=HEADERS, timeout=15)
                resp.raise_for_status()
                parsed = feedparser.parse(resp.content)
            except Exception as exc:
                errors[source_name] = str(exc)
                per_source[source_name] = 0
                continue

            entries = parsed.get("entries", [])
            per_source[source_name] = len(entries)
            total_fetched += len(entries)

            rows: list[tuple[str, str, str, str, str, str, str, str]] = []
            for entry in entries:
                headline = strip_html(entry.get("title", ""), max_len=300)
                if not headline:
                    continue
                url = (entry.get("link") or "").strip()
                hash_input = url if url else f"{source_name}:{headline}"
                url_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()

                summary = strip_html(
                    entry.get("summary") or entry.get("description") or "",
                    max_len=500,
                )
                published_at = parse_published_at(entry)
                tags = [
                    t.get("term", "").strip()
                    for t in entry.get("tags", [])
                    if t.get("term")
                ]
                mentioned = extract_mentioned_tickers(f"{headline} {summary}", matchers)

                rows.append(
                    (
                        published_at,
                        source_name,
                        headline,
                        summary,
                        url,
                        url_hash,
                        json.dumps(mentioned),
                        json.dumps(tags),
                    )
                )

            if rows:
                before = conn.total_changes
                conn.executemany(insert_sql, rows)
                total_inserted += conn.total_changes - before

    return {
        "total_fetched": total_fetched,
        "total_inserted": total_inserted,
        "per_source_fetched": per_source,
        "errors": errors,
    }


if __name__ == "__main__":
    result = scrape_rss_feeds()
    print("RSS scrape complete:")
    print(f"  total_fetched: {result['total_fetched']}")
    print(f"  total_inserted: {result['total_inserted']}")
    print(f"  per_source: {result['per_source_fetched']}")
    if result["errors"]:
        print(f"  errors: {result['errors']}")
