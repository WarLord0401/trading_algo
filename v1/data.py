"""Read the source snapshot and construct close-time features and outcomes."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

RETURN_WINDOWS = (1, 2, 5, 10, 20, 60)
SUMMARY_WINDOWS = (5, 20, 60)
FEATURES = (
    *(f"return_{window}" for window in RETURN_WINDOWS),
    *(f"volatility_{window}" for window in SUMMARY_WINDOWS),
    *(f"close_to_mean_{window}" for window in SUMMARY_WINDOWS),
    *(f"volume_to_mean_{window}" for window in SUMMARY_WINDOWS),
    "day_range",
    "candle_body",
    "overnight_gap",
)
TARGET_DEFINITION = "Up when market_daily.close at T+5 is strictly higher than close at T."


def load_snapshot(db: Path, through: str) -> tuple[pd.DataFrame, pd.DatetimeIndex, str]:
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        calendar = pd.DatetimeIndex(
            pd.read_sql_query(
                """
                SELECT DISTINCT date FROM market_daily
                WHERE date <= ? AND close > 0 AND volume > 0
                ORDER BY date
                """,
                conn,
                params=(through,),
                parse_dates=["date"],
            )["date"],
            name="date",
        )
        prices = pd.read_sql_query(
            """
            SELECT m.date, m.ticker, m.open, m.high, m.low, m.close, m.volume,
                   CASE WHEN i.series = 'ETF' THEN 'etf' ELSE 'equity' END AS cohort
            FROM market_daily AS m
            JOIN instruments AS i ON i.ticker = m.ticker
            LEFT JOIN instrument_lifecycle AS l ON l.ticker = m.ticker
            WHERE m.date <= ?
              AND (i.is_nifty500 = 1 OR i.series = 'ETF')
              AND m.date >= COALESCE(l.listed_date, '1900-01-01')
              AND m.date <= COALESCE(l.delisted_date, '9999-12-31')
            ORDER BY m.ticker, m.date
            """,
            conn,
            params=(through,),
            parse_dates=["date"],
        )
    if calendar.empty or prices.empty:
        raise ValueError("No eligible calendar or price history in the source database")

    digest = hashlib.sha256()
    digest.update(pd.util.hash_array(calendar.to_numpy()).tobytes())
    digest.update(pd.util.hash_pandas_object(prices, index=False).to_numpy().tobytes())
    return prices, calendar, digest.hexdigest()


def build_examples(
    prices: pd.DataFrame, calendar: pd.DatetimeIndex, horizon: int,
) -> pd.DataFrame:
    """Use the common session grid so that a missing ticker bar never shifts T+5."""
    cohorts = prices.drop_duplicates("ticker").set_index("ticker")["cohort"]
    grid = pd.MultiIndex.from_product([cohorts.index, calendar], names=["ticker", "date"])
    bars = prices.set_index(["ticker", "date"]).drop(columns="cohort").reindex(grid)
    bars = bars.replace([np.inf, -np.inf], np.nan)
    volume = bars["volume"].where(bars["volume"] > 0)
    close = bars["close"].where(bars["close"].gt(0) & volume.notna())
    close_group = close.groupby(level="ticker", sort=False)
    volume_group = volume.groupby(level="ticker", sort=False)
    previous_close = close_group.shift()
    daily_return = close / previous_close - 1

    frame = pd.DataFrame({"reference_close": close}, index=grid)
    for window in RETURN_WINDOWS:
        frame[f"return_{window}"] = close / close_group.shift(window) - 1

    return_group = daily_return.groupby(level="ticker", sort=False)
    for window in SUMMARY_WINDOWS:
        frame[f"volatility_{window}"] = return_group.transform(
            lambda values: values.rolling(window, min_periods=window).std()
        )
        mean_close = close_group.transform(
            lambda values: values.rolling(window, min_periods=window).mean()
        )
        mean_volume = volume_group.transform(
            lambda values: values.rolling(window, min_periods=window).mean()
        )
        frame[f"close_to_mean_{window}"] = close / mean_close - 1
        frame[f"volume_to_mean_{window}"] = volume / mean_volume

    frame["day_range"] = (bars["high"] - bars["low"]) / close
    frame["candle_body"] = (close - bars["open"]) / close
    frame["overnight_gap"] = bars["open"] / previous_close - 1

    frame["target_close"] = close_group.shift(-horizon)
    frame["forward_return"] = frame["target_close"] / close - 1
    frame["up"] = (frame["forward_return"] > 0).where(frame["forward_return"].notna())
    target_dates = pd.Series(calendar, index=calendar).shift(-horizon)
    frame["target_date"] = frame.index.get_level_values("date").map(target_dates)
    frame["cohort"] = frame.index.get_level_values("ticker").map(cohorts)
    return frame.replace([np.inf, -np.inf], np.nan).dropna(subset=list(FEATURES)).reset_index()
