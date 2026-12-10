"""Phase 1C: Backfill 5-year daily OHLCV for active NSE equities and global macro indicators."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db

MACRO_SYMBOLS: dict[str, str] = {
    "^NSEI": "Nifty 50",
    "^INDIAVIX": "India VIX",
    "^GSPC": "S&P 500",
    "INR=X": "USD/INR",
    "BZ=F": "Brent Crude",
    "GC=F": "Gold",
    "^TNX": "US 10Y Yield",
}


def _clean_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _clean_int(val: object) -> int | None:
    num = _clean_float(val)
    return int(num) if num is not None else None


def backfill_macro(
    db_path: Path = DEFAULT_DB_PATH,
    period: str = "5y",
) -> dict[str, int]:
    """Download daily close & pct_change for global macro symbols into macro_daily."""
    init_db(db_path)
    symbols = list(MACRO_SYMBOLS.keys())
    raw = yf.download(
        tickers=symbols,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=False,
        progress=False,
    )

    rows: list[tuple[str, str, str, float, float | None]] = []
    per_symbol_counts: dict[str, int] = {}

    for sym, name in MACRO_SYMBOLS.items():
        if isinstance(raw.columns, pd.MultiIndex):
            if sym not in raw.columns.get_level_values(0):
                per_symbol_counts[sym] = 0
                continue
            df = raw[sym].copy()
        else:
            df = raw.copy()

        if df.empty or "Close" not in df.columns:
            per_symbol_counts[sym] = 0
            continue

        df = df[["Close"]].dropna(subset=["Close"]).sort_index()
        df["pct_change"] = df["Close"].pct_change() * 100.0

        count = 0
        for idx, r in df.iterrows():
            close_val = _clean_float(r["Close"])
            if close_val is None:
                continue
            date_str = pd.Timestamp(idx).strftime("%Y-%m-%d")
            pct_val = _clean_float(r["pct_change"])
            rows.append((date_str, sym, name, close_val, pct_val))
            count += 1
        per_symbol_counts[sym] = count

    upsert_sql = """
    INSERT INTO macro_daily (date, symbol, name, close, pct_change)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(date, symbol) DO UPDATE SET
        name = excluded.name,
        close = excluded.close,
        pct_change = excluded.pct_change;
    """
    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, rows)

    return per_symbol_counts


def backfill_equities(
    db_path: Path = DEFAULT_DB_PATH,
    period: str = "5y",
    chunk_size: int = 50,
) -> dict[str, object]:
    """Download daily OHLCV for all active instruments into market_daily."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        active_rows = conn.execute(
            "SELECT ticker, yf_symbol FROM instruments WHERE is_active = 1 ORDER BY ticker;"
        ).fetchall()

    ticker_pairs = [(r["ticker"], r["yf_symbol"]) for r in active_rows]
    if not ticker_pairs:
        return {"total_rows": 0, "tickers_with_data": 0, "missing_tickers": []}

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

    total_rows = 0
    tickers_with_data = 0
    missing_tickers: list[str] = []

    total_chunks = (len(ticker_pairs) + chunk_size - 1) // chunk_size

    for chunk_idx in range(total_chunks):
        chunk = ticker_pairs[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
        yf_symbols = [yf_sym for _, yf_sym in chunk]

        raw = yf.download(
            tickers=yf_symbols,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )

        batch_rows: list[tuple[str, str, float | None, float | None, float | None, float, float | None, int | None]] = []

        for ticker, yf_sym in chunk:
            if isinstance(raw.columns, pd.MultiIndex):
                if yf_sym not in raw.columns.get_level_values(0):
                    missing_tickers.append(ticker)
                    continue
                df = raw[yf_sym].copy()
            else:
                df = raw.copy()

            if df.empty or "Close" not in df.columns:
                missing_tickers.append(ticker)
                continue

            df = df.dropna(subset=["Close"])
            if df.empty:
                missing_tickers.append(ticker)
                continue

            tickers_with_data += 1
            for idx, r in df.iterrows():
                close_val = _clean_float(r.get("Close"))
                if close_val is None:
                    continue
                date_str = pd.Timestamp(idx).strftime("%Y-%m-%d")
                batch_rows.append(
                    (
                        date_str,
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
            total_rows += len(batch_rows)

        print(
            f"Chunk {chunk_idx + 1}/{total_chunks}: upserted {len(batch_rows)} rows "
            f"(running total: {total_rows})"
        )

    return {
        "total_rows": total_rows,
        "tickers_with_data": tickers_with_data,
        "missing_tickers": missing_tickers,
    }


def verify_market_db(db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Return summary stats and file size for market_daily and macro_daily."""
    with get_connection(db_path) as conn:
        mkt = conn.execute(
            "SELECT COUNT(*) AS rows, COUNT(DISTINCT ticker) AS tickers, MIN(date) AS min_d, MAX(date) AS max_d FROM market_daily;"
        ).fetchone()
        mac = conn.execute(
            "SELECT COUNT(*) AS rows, COUNT(DISTINCT symbol) AS symbols, MIN(date) AS min_d, MAX(date) AS max_d FROM macro_daily;"
        ).fetchone()

    size_mb = db_path.stat().st_size / (1024 * 1024) if db_path.exists() else 0.0
    return {
        "market_daily_rows": mkt["rows"],
        "market_daily_tickers": mkt["tickers"],
        "market_daily_range": f"{mkt['min_d']} -> {mkt['max_d']}",
        "macro_daily_rows": mac["rows"],
        "macro_daily_symbols": mac["symbols"],
        "macro_daily_range": f"{mac['min_d']} -> {mac['max_d']}",
        "db_size_mb": round(size_mb, 2),
    }


if __name__ == "__main__":
    print("Backfilling global macro (5y)...")
    macro_stats = backfill_macro()
    print("Macro rows per symbol:", macro_stats)

    print("\nBackfilling Nifty 500 equities (5y)...")
    eq_stats = backfill_equities()
    print("Equities backfill summary:", eq_stats)

    print("\nDatabase verification:")
    print(verify_market_db())
