"""Map events_log headlines to affected stocks via direct entity match and entity_exposure routing."""

from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db

IST = timezone(timedelta(hours=5, minutes=30))

BULLISH_TERMS = {
    "surge", "surges", "rally", "rallies", "jump", "jumps", "soar", "soars",
    "gain", "gains", "approval", "approved", "win", "wins", "order win", "loi",
    "upgrade", "upgraded", "beat", "beats", "record profit", "profit jumps",
    "bullish", "breakout", "rate cut", "stimulus", "pli", "expansion", "deal",
    "buyback", "dividend", "boost", "boosts", "strong", "growth",
}

BEARISH_TERMS = {
    "fall", "falls", "slump", "slumps", "crash", "crashes", "plunge", "plunges",
    "drop", "drops", "loss", "losses", "penalty", "fine", "fined", "probe",
    "fraud", "scandal", "ban", "banned", "tariff", "tariffs", "war", "conflict",
    "blockade", "downgrade", "downgraded", "bearish", "miss", "misses",
    "rate hike", "hikes repo", "inflation", "default", "debt", "selloff", "weak",
    "decline", "declines", "warning", "heatwave", "flood", "cyclone", "drought",
}

HIGH_SURPRISE_RE = re.compile(
    r"\b(rbi|fomc|fed|tariff|war|blockade|crash|surge|plunge|approval|loi|order win|fraud|probe|penalty|ban|pli|semiconductor)\b",
    re.IGNORECASE,
)

# Extra aliases to catch portfolio & major stocks reliably
EXTRA_ALIASES: list[tuple[str, re.Pattern[str]]] = [
    ("CANBK", re.compile(r"\bcanara bank\b", re.IGNORECASE)),
    ("TATASTEEL", re.compile(r"\btata steel\b", re.IGNORECASE)),
    ("IRFC", re.compile(r"\b(?:irfc|indian railway finance)\b", re.IGNORECASE)),
    ("YESBANK", re.compile(r"\byes bank\b", re.IGNORECASE)),
    ("RPOWER", re.compile(r"\breliance power\b", re.IGNORECASE)),
    ("TEJASNET", re.compile(r"\btejas networks\b", re.IGNORECASE)),
    ("ZEEL", re.compile(r"\b(?:zeel|zee entertainment)\b", re.IGNORECASE)),
    ("GVKPIL", re.compile(r"\bgvk power\b", re.IGNORECASE)),
    ("VAML", re.compile(r"\bvedanta aluminium\b", re.IGNORECASE)),
    ("GOLDIETF", re.compile(r"\bgold etf\b", re.IGNORECASE)),
    ("TATSILV", re.compile(r"\bsilver etf\b", re.IGNORECASE)),
]

CRUDE_RE = re.compile(r"\b(?:brent|crude oil|opec|red sea|hormuz|oil price)\b", re.IGNORECASE)
RATE_RE = re.compile(r"\b(?:rbi|repo rate|monetary policy|fed rate|rate hike|rate cut|bond yield|inflation|cpi)\b", re.IGNORECASE)
USD_EXPORT_RE = re.compile(r"\b(?:us tariff|tariffs|usd|rupee|us fed|us export|trump tariff)\b", re.IGNORECASE)
DEFENSE_RE = re.compile(r"\b(?:defense|defence|missile|shipbuilding|hal|bel)\b", re.IGNORECASE)
PLI_RE = re.compile(r"\b(?:pli|semiconductor|fab|electronics manufacturing)\b", re.IGNORECASE)
GOLD_RE = re.compile(r"\b(?:gold price|gold import|bullion|jewellery|gold etf)\b", re.IGNORECASE)
SILVER_RE = re.compile(r"\b(?:silver price|silver etf)\b", re.IGNORECASE)
PERSONAL_FINANCE_NOISE_RE = re.compile(
    r"\b(?:mutual fund|sip|fd rate|fixed deposit|credit card|personal loan|income tax)\b",
    re.IGNORECASE,
)
MACRO_LINK_SCALE = 0.15


def score_polarity(text: str) -> tuple[float, float]:
    """Return (polarity [-1..1], surprise_score [0..1]) from financial keyword counts."""
    lower = text.lower()
    words = set(re.findall(r"[a-z]+", lower))
    bull = sum(1 for t in BULLISH_TERMS if (" " in t and t in lower) or (t in words))
    bear = sum(1 for t in BEARISH_TERMS if (" " in t and t in lower) or (t in words))
    total = bull + bear
    polarity = round((bull - bear) / total, 3) if total > 0 else 0.0
    surprise = 0.75 if HIGH_SURPRISE_RE.search(text) else 0.50
    return polarity, surprise


def compute_effective_trade_date(published_at: str, trading_dates: list[str]) -> str:
    """Map UTC ISO timestamp to the earliest IST trading date that can react (zero look-ahead)."""
    try:
        dt_utc = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    except ValueError:
        return trading_dates[-1] if trading_dates else published_at[:10]

    dt_ist = dt_utc.astimezone(IST)
    date_str = dt_ist.strftime("%Y-%m-%d")

    if not trading_dates:
        return date_str

    idx = bisect_left(trading_dates, date_str)
    is_trading_day = idx < len(trading_dates) and trading_dates[idx] == date_str

    if is_trading_day and (dt_ist.hour, dt_ist.minute) <= (15, 30):
        return date_str

    # After 15:30 IST or non-trading day -> next available trading day
    next_idx = bisect_right(trading_dates, date_str)
    if next_idx < len(trading_dates):
        return trading_dates[next_idx]
    return date_str


def map_all_events(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Populate event_stock_links for all events in events_log."""
    init_db(db_path)

    with get_connection(db_path) as conn:
        trading_dates = [
            r["date"]
            for r in conn.execute(
                "SELECT DISTINCT date FROM market_daily ORDER BY date;"
            ).fetchall()
        ]
        active_set = {
            r["ticker"]
            for r in conn.execute(
                "SELECT ticker FROM instruments WHERE is_active = 1;"
            ).fetchall()
        }
        exposure_rows = conn.execute(
            "SELECT ticker, crude_sensitivity, usd_export_pct, rate_sensitivity, policy_tags FROM entity_exposure;"
        ).fetchall()
        lifecycle_rows = conn.execute(
            "SELECT ticker, prev_ticker, listed_date FROM instrument_lifecycle WHERE prev_ticker IS NOT NULL;"
        ).fetchall()
        existing_scores = {
            r["event_id"]: (float(r["polarity"]), float(r["surprise_score"]))
            for r in conn.execute(
                "SELECT DISTINCT event_id, polarity, surprise_score FROM event_stock_links;"
            ).fetchall()
        }
        events = conn.execute(
            "SELECT id, published_at, pillar, headline, summary, tickers_mentioned FROM events_log ORDER BY id;"
        ).fetchall()

    prev_ticker_aliases: list[tuple[str, re.Pattern[str]]] = []
    for lr in lifecycle_rows:
        t, pt = lr["ticker"], lr["prev_ticker"]
        if t in active_set and pt and len(pt) >= 4 and pt.isalpha():
            prev_ticker_aliases.append((t, re.compile(rf"\b{re.escape(pt)}\b", re.IGNORECASE)))

    # Precompute exposure buckets for fast routing
    crude_stocks = [
        (r["ticker"], float(r["crude_sensitivity"]))
        for r in exposure_rows
        if abs(float(r["crude_sensitivity"])) >= 0.50 and r["ticker"] in active_set
    ]
    rate_stocks = [
        (r["ticker"], float(r["rate_sensitivity"]))
        for r in exposure_rows
        if abs(float(r["rate_sensitivity"])) >= 0.50 and r["ticker"] in active_set
    ]
    usd_stocks = [
        (r["ticker"], round(float(r["usd_export_pct"]) / 100.0, 2))
        for r in exposure_rows
        if float(r["usd_export_pct"]) >= 45.0 and r["ticker"] in active_set
    ]
    defense_stocks = [
        r["ticker"]
        for r in exposure_rows
        if "Defense" in (r["policy_tags"] or "") and r["ticker"] in active_set
    ]
    pli_stocks = [
        r["ticker"]
        for r in exposure_rows
        if ("PLI" in (r["policy_tags"] or "") or "Electronics" in (r["policy_tags"] or ""))
        and r["ticker"] in active_set
    ]
    gold_stocks = [
        r["ticker"]
        for r in exposure_rows
        if "Gold" in (r["policy_tags"] or "") and r["ticker"] in active_set
    ]
    silver_stocks = [
        r["ticker"]
        for r in exposure_rows
        if "Silver" in (r["policy_tags"] or "") and r["ticker"] in active_set
    ]

    link_rows: list[tuple[int, str, str, float, float, float, str]] = []
    direct_count = 0
    macro_count = 0

    for ev in events:
        event_id = ev["id"]
        text = f"{ev['headline']} {ev['summary'] or ''}"
        if event_id in existing_scores:
            polarity, surprise = existing_scores[event_id]
        else:
            polarity, surprise = score_polarity(text)
        trade_date = compute_effective_trade_date(ev["published_at"], trading_dates)

        # 1. Direct entity matches (including historical symbol-change aliases)
        direct_tickers: set[str] = set()
        try:
            mentioned = json.loads(ev["tickers_mentioned"] or "[]")
            direct_tickers.update(t for t in mentioned if t in active_set)
        except json.JSONDecodeError:
            pass

        for ticker, pat in EXTRA_ALIASES:
            if ticker in active_set and pat.search(text):
                direct_tickers.add(ticker)
        for ticker, pat in prev_ticker_aliases:
            if pat.search(text):
                direct_tickers.add(ticker)

        for ticker in direct_tickers:
            link_rows.append(
                (event_id, ticker, "direct", 1.0, polarity, surprise, trade_date)
            )
            direct_count += 1

        # 2. Macro / policy exposure routing (skip personal-finance noise; scale down vs direct)
        routed: dict[str, float] = {}
        if not PERSONAL_FINANCE_NOISE_RE.search(text):
            if CRUDE_RE.search(text):
                for t, w in crude_stocks:
                    routed[t] = w
            if RATE_RE.search(text):
                for t, w in rate_stocks:
                    if t not in routed:
                        routed[t] = w
            if USD_EXPORT_RE.search(text):
                for t, w in usd_stocks:
                    if t not in routed:
                        routed[t] = w
            if DEFENSE_RE.search(text):
                for t in defense_stocks:
                    routed.setdefault(t, 0.75)
            if PLI_RE.search(text):
                for t in pli_stocks:
                    routed.setdefault(t, 0.75)
            if GOLD_RE.search(text):
                for t in gold_stocks:
                    routed.setdefault(t, 0.80)
            if SILVER_RE.search(text):
                for t in silver_stocks:
                    routed.setdefault(t, 0.80)

        for ticker, weight in routed.items():
            if ticker in direct_tickers:
                continue
            scaled_weight = round(weight * MACRO_LINK_SCALE, 3)
            link_rows.append(
                (event_id, ticker, "macro_exposure", scaled_weight, polarity, surprise, trade_date)
            )
            macro_count += 1

    upsert_sql = """
    INSERT INTO event_stock_links (
        event_id, ticker, link_type, impact_weight, polarity, surprise_score, effective_trade_date
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(event_id, ticker) DO UPDATE SET
        link_type = excluded.link_type,
        impact_weight = excluded.impact_weight,
        polarity = excluded.polarity,
        surprise_score = excluded.surprise_score,
        effective_trade_date = excluded.effective_trade_date;
    """

    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, link_rows)
        total_links = conn.execute("SELECT COUNT(*) FROM event_stock_links;").fetchone()[0]
        portfolio_links = conn.execute(
            "SELECT COUNT(*) FROM event_stock_links WHERE ticker IN (SELECT ticker FROM portfolio_holdings);"
        ).fetchone()[0]

    return {
        "events_processed": len(events),
        "direct_links": direct_count,
        "macro_exposure_links": macro_count,
        "total_links_in_db": total_links,
        "portfolio_links": portfolio_links,
    }


if __name__ == "__main__":
    stats = map_all_events()
    print("News-to-stock mapping complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
