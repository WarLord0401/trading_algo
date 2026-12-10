"""Load user portfolio holdings, register any missing ETFs/stocks, and backfill their OHLCV."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db
from src.ingest.market_data import _clean_float, _clean_int

PORTFOLIO_CSV_PATH = PROJECT_ROOT / "data" / "portfolio.csv"

# Broker legacy symbol -> canonical NSE symbol
SYMBOL_ALIASES: dict[str, str] = {
    "ICICIGOLD": "GOLDIETF",
    "ICICINIFTY": "NIFTYIETF",
    "ICICINXT50": "NEXT50IETF",
}

# Metadata for ETFs not present in NSE EQUITY_L.csv
ETF_METADATA: dict[str, tuple[str, str, float, float, float, list[str]]] = {
    "GOLDIETF": ("ICICI Prudential Gold ETF", "Commodities - Gold", 0.0, 0.0, -0.2, ["Gold", "ETF"]),
    "NIFTYIETF": ("ICICI Prudential Nifty 50 ETF", "Index ETF", -0.1, 15.0, -0.4, ["Nifty50", "ETF"]),
    "NEXT50IETF": ("ICICI Prudential Nifty Next 50 ETF", "Index ETF", -0.1, 10.0, -0.4, ["NiftyNext50", "ETF"]),
    "TATSILV": ("Tata Silver Exchange Traded Fund", "Commodities - Silver", 0.0, 0.0, -0.2, ["Silver", "ETF"]),
}

# Default exposure for non-Nifty500 portfolio stocks
EXTRA_EXPOSURE: dict[str, tuple[str, float, float, float, list[str]]] = {
    "GVKPIL": ("Power", -0.2, 0.0, -0.5, ["Power", "Infra"]),
}

# (platform, broker_symbol, qty, avg_buy_price)
INITIAL_HOLDINGS: list[tuple[str, str, float, float]] = [
    ("ICICI Direct", "CANBK", 3, 118.66),
    ("ICICI Direct", "ICICIGOLD", 55, 123.65),
    ("ICICI Direct", "ICICINIFTY", 2, 294.41),
    ("ICICI Direct", "ICICINXT50", 7, 77.52),
    ("ICICI Direct", "RPOWER", 8, 24.93),
    ("ICICI Direct", "TATASTEEL", 2, 165.90),
    ("ICICI Direct", "TATSILV", 189, 23.18),
    ("ICICI Direct", "TEJASNET", 2, 377.80),
    ("ICICI Direct", "VAML", 6, 420.32),
    ("ICICI Direct", "ZEEL", 30, 76.62),
    ("Dhan", "GVKPIL", 1, 3.46),
    ("Dhan", "IRFC", 1, 145.00),
    ("Dhan", "RPOWER", 1, 46.38),
    ("Dhan", "YESBANK", 2, 23.96),
]


def save_initial_portfolio_csv(csv_path: Path = PORTFOLIO_CSV_PATH) -> Path:
    """Write initial portfolio holdings (per platform) to data/portfolio.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["platform", "broker_symbol", "ticker", "qty", "avg_buy_price"])
        for platform, raw_sym, qty, avg_price in INITIAL_HOLDINGS:
            canonical = SYMBOL_ALIASES.get(raw_sym.upper(), raw_sym.upper())
            writer.writerow([platform, raw_sym.upper(), canonical, qty, avg_price])
    return csv_path


def load_portfolio(
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Path = PORTFOLIO_CSV_PATH,
) -> list[dict[str, object]]:
    """Register missing ETFs, aggregate/upsert portfolio_holdings, and backfill missing OHLCV."""
    init_db(db_path)
    if not csv_path.exists():
        save_initial_portfolio_csv(csv_path)

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    # Aggregate across platforms by canonical ticker
    agg: dict[str, dict[str, object]] = defaultdict(
        lambda: {"qty": 0.0, "cost": 0.0, "platforms": [], "aliases": []}
    )
    for row in raw_rows:
        ticker = row["ticker"].strip().upper()
        broker_sym = row["broker_symbol"].strip().upper()
        platform = (row.get("platform") or "Default").strip()
        qty = float(row["qty"])
        avg_price = float(row["avg_buy_price"])

        entry = agg[ticker]
        entry["qty"] = float(entry["qty"]) + qty
        entry["cost"] = float(entry["cost"]) + (qty * avg_price)
        if platform not in entry["platforms"]:
            entry["platforms"].append(platform)
        if broker_sym != ticker and broker_sym not in entry["aliases"]:
            entry["aliases"].append(broker_sym)

    tickers_to_backfill: list[tuple[str, str]] = []

    with get_connection(db_path) as conn:
        for ticker, info in agg.items():
            total_qty = float(info["qty"])
            weighted_ap = round(float(info["cost"]) / total_qty, 4) if total_qty > 0 else 0.0
            platforms: list[str] = info["platforms"]
            aliases: list[str] = info["aliases"]

            exists = conn.execute(
                "SELECT ticker, yf_symbol FROM instruments WHERE ticker = ?;", (ticker,)
            ).fetchone()

            if not exists and ticker in ETF_METADATA:
                name, sector, crude, usd_pct, rate, tags = ETF_METADATA[ticker]
                yf_sym = f"{ticker}.NS"
                conn.execute(
                    """
                    INSERT INTO instruments (
                        ticker, yf_symbol, company_name, sector, series, is_fno, is_nifty500, is_active
                    ) VALUES (?, ?, ?, ?, 'ETF', 0, 0, 1);
                    """,
                    (ticker, yf_sym, name, sector),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO entity_exposure (
                        ticker, sector, crude_sensitivity, usd_export_pct, rate_sensitivity, policy_tags
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (ticker, sector, crude, usd_pct, rate, json.dumps(tags)),
                )
            else:
                yf_sym = exists["yf_symbol"] if exists else f"{ticker}.NS"
                conn.execute(
                    "UPDATE instruments SET is_active = 1 WHERE ticker = ?;", (ticker,)
                )
                if ticker in EXTRA_EXPOSURE:
                    sector, crude, usd_pct, rate, tags = EXTRA_EXPOSURE[ticker]
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO entity_exposure (
                            ticker, sector, crude_sensitivity, usd_export_pct, rate_sensitivity, policy_tags
                        ) VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (ticker, sector, crude, usd_pct, rate, json.dumps(tags)),
                    )

            has_mkt = conn.execute(
                "SELECT 1 FROM market_daily WHERE ticker = ? LIMIT 1;", (ticker,)
            ).fetchone()
            if not has_mkt:
                tickers_to_backfill.append((ticker, yf_sym))

            note_parts = [f"Platforms: {', '.join(platforms)}"]
            if aliases:
                note_parts.append(f"Broker symbol: {', '.join(aliases)}")
            notes = " | ".join(note_parts)

            conn.execute(
                """
                INSERT INTO portfolio_holdings (ticker, qty, avg_buy_price, notes, updated_at)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(ticker) DO UPDATE SET
                    qty = excluded.qty,
                    avg_buy_price = excluded.avg_buy_price,
                    notes = excluded.notes,
                    updated_at = datetime('now');
                """,
                (ticker, total_qty, weighted_ap, notes),
            )

    if tickers_to_backfill:
        yf_syms = [yf_sym for _, yf_sym in tickers_to_backfill]
        raw = yf.download(
            tickers=yf_syms,
            period="5y",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )
        upsert_sql = """
        INSERT INTO market_daily (date, ticker, open, high, low, close, adj_close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(date, ticker) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            adj_close = excluded.adj_close,
            volume = excluded.volume;
        """
        batch_rows = []
        for ticker, yf_sym in tickers_to_backfill:
            df = raw[yf_sym].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
            if df.empty or "Close" not in df.columns:
                continue
            df = df.dropna(subset=["Close"])
            for idx, r in df.iterrows():
                close_val = _clean_float(r.get("Close"))
                if close_val is None:
                    continue
                batch_rows.append(
                    (
                        pd.Timestamp(idx).strftime("%Y-%m-%d"),
                        ticker,
                        _clean_float(r.get("Open")),
                        _clean_float(r.get("High")),
                        _clean_float(r.get("Low")),
                        close_val,
                        _clean_float(r.get("Adj Close")),
                        _clean_int(r.get("Volume")),
                    )
                )
        if batch_rows:
            with get_connection(db_path) as conn:
                conn.executemany(upsert_sql, batch_rows)

    with get_connection(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                p.ticker,
                p.qty,
                p.avg_buy_price,
                i.series,
                i.is_fno,
                (SELECT close FROM market_daily m WHERE m.ticker = p.ticker ORDER BY date DESC LIMIT 1) AS last_close,
                (SELECT COUNT(*) FROM market_daily m WHERE m.ticker = p.ticker) AS history_days,
                p.notes
            FROM portfolio_holdings p
            JOIN instruments i ON i.ticker = p.ticker
            ORDER BY p.ticker;
            """
        ).fetchall()

    return [dict(r) for r in summary]


if __name__ == "__main__":
    save_initial_portfolio_csv()
    rows = load_portfolio()
    print(f"Loaded {len(rows)} portfolio holdings:")
    for r in rows:
        pnl_pct = (
            ((r["last_close"] - r["avg_buy_price"]) / r["avg_buy_price"]) * 100.0
            if r["last_close"] and r["avg_buy_price"]
            else None
        )
        pnl_str = f"{pnl_pct:+.2f}%" if pnl_pct is not None else "N/A"
        print(
            f"  {r['ticker']:10s} | qty={r['qty']:5g} | AP={r['avg_buy_price']:7.2f} | "
            f"last={r['last_close'] or 0:7.2f} ({pnl_str}) | FnO={r['is_fno']} | days={r['history_days']} | {r['notes'] or ''}"
        )
