"""Backfill 60-day 15-minute intraday OHLCV bars into intraday_15m via yfinance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db
from src.ingest.market_data import _clean_float, _clean_int


def backfill_intraday_15m(
    db_path: Path = DEFAULT_DB_PATH,
    period: str = "60d",
    chunk_size: int = 50,
    portfolio_only: bool = False,
) -> dict[str, object]:
    """Download 15-minute OHLCV bars for active instruments (or portfolio only)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if portfolio_only:
            active_rows = conn.execute(
                """
                SELECT i.ticker, i.yf_symbol
                FROM portfolio_holdings p
                JOIN instruments i ON i.ticker = p.ticker
                ORDER BY i.ticker;
                """
            ).fetchall()
        else:
            active_rows = conn.execute(
                "SELECT ticker, yf_symbol FROM instruments WHERE is_active = 1 ORDER BY ticker;"
            ).fetchall()

    ticker_pairs = [(r["ticker"], r["yf_symbol"]) for r in active_rows]
    if not ticker_pairs:
        return {"total_rows": 0, "tickers_with_data": 0, "missing_tickers": []}

    upsert_sql = """
    INSERT INTO intraday_15m (timestamp, ticker, open, high, low, close, volume)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(timestamp, ticker) DO UPDATE SET
        open = excluded.open,
        high = excluded.high,
        low = excluded.low,
        close = excluded.close,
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
            interval="15m",
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )

        batch_rows = []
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
                ts = pd.Timestamp(idx)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("UTC")
                ts_str = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
                batch_rows.append(
                    (
                        ts_str,
                        ticker,
                        _clean_float(r.get("Open")),
                        _clean_float(r.get("High")),
                        _clean_float(r.get("Low")),
                        close_val,
                        _clean_int(r.get("Volume")),
                    )
                )

        if batch_rows:
            with get_connection(db_path) as conn:
                conn.executemany(upsert_sql, batch_rows)
            total_rows += len(batch_rows)

        print(
            f"15m Chunk {chunk_idx + 1}/{total_chunks}: upserted {len(batch_rows)} rows "
            f"(running total: {total_rows})"
        )

    return {
        "total_rows": total_rows,
        "tickers_with_data": tickers_with_data,
        "missing_tickers": missing_tickers,
    }


if __name__ == "__main__":
    print("Backfilling 60-day 15m intraday bars for active universe...")
    stats = backfill_intraday_15m()
    print("15m backfill summary:", stats)
