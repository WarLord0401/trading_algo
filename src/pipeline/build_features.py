"""Point-in-time daily feature builder (Sub-Phase 1.3 & 1.4).

Enforces:
- Listing-date filtering (removes Yahoo Finance pre-listing anomalies)
- Explicit feature_cutoff_utc (08:45 IST on T+1 for T+1 Open execution)
- Point-in-time macro join (available_at_utc <= feature_cutoff_utc)
- Deduplicated causal news aggregation (is_cluster_rep = 1, available_at_utc <= feature_cutoff_utc)
- Executable 5-day targets aligned to T+1 Open -> T+5 Close (fwd_abs_ret_5d, fwd_ar_5d, mae_5d, mfe_5d, tp_before_sl)
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db
from src.pipeline.temporal import (
    align_point_in_time_macro,
    assert_no_future_leakage,
    premarket_cutoff_utc,
)

IST = timezone(timedelta(hours=5, minutes=30))


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _next_weekday(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)
    while dt.weekday() >= 5:
        dt += timedelta(days=1)
    return dt.strftime("%Y-%m-%d")


def _compute_tp_sl_and_excursions(
    df: pd.DataFrame, tp_pct: float = 5.0, sl_pct: float = -2.0
) -> pd.DataFrame:
    """Compute MAE, MFE, and conservative SL-first tp_before_sl over T+1..T+5."""
    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    tickers = df["ticker"].to_numpy()
    dates = df["date"].to_numpy()

    exec_date = np.empty(n, dtype=object)
    label_end = np.empty(n, dtype=object)
    entry_open_t1 = np.full(n, np.nan)
    fwd_abs_ret_5d = np.full(n, np.nan)
    mae_5d = np.full(n, np.nan)
    mfe_5d = np.full(n, np.nan)
    tp_before_sl = np.full(n, np.nan)

    # Identify ticker group boundaries (df sorted by ticker, date)
    starts = np.flatnonzero(np.r_[True, tickers[1:] != tickers[:-1]])
    ends = np.r_[starts[1:], n]

    for s, e in zip(starts, ends):
        for i in range(s, e):
            if i + 1 < e:
                exec_date[i] = dates[i + 1]
                op = opens[i + 1]
                if op > 0 and not np.isnan(op):
                    entry_open_t1[i] = op
            else:
                exec_date[i] = None

            if i + 5 < e:
                label_end[i] = dates[i + 5]
                op = entry_open_t1[i]
                c5 = closes[i + 5]
                if not np.isnan(op) and op > 0 and not np.isnan(c5):
                    fwd_abs_ret_5d[i] = ((c5 / op) - 1.0) * 100.0
                    win_lo = np.nanmin(lows[i + 1 : i + 6])
                    win_hi = np.nanmax(highs[i + 1 : i + 6])
                    mae_5d[i] = ((win_lo / op) - 1.0) * 100.0
                    mfe_5d[i] = ((win_hi / op) - 1.0) * 100.0

                    # Conservative intrabar ordering: check SL first on every day k in [1..5]
                    outcome = 0
                    for k in range(i + 1, i + 6):
                        day_lo_ret = ((lows[k] / op) - 1.0) * 100.0
                        day_hi_ret = ((highs[k] / op) - 1.0) * 100.0
                        if day_lo_ret <= sl_pct:
                            outcome = -1
                            break
                        if day_hi_ret >= tp_pct:
                            outcome = 1
                            break
                    tp_before_sl[i] = outcome
            else:
                label_end[i] = None

    return pd.DataFrame(
        {
            "execution_date": exec_date,
            "label_end_date": label_end,
            "entry_open_t1": entry_open_t1,
            "fwd_abs_ret_5d": fwd_abs_ret_5d,
            "mae_5d": mae_5d,
            "mfe_5d": mfe_5d,
            "tp_before_sl": tp_before_sl,
        },
        index=df.index,
    )


def build_daily_features(
    db_path: Path = DEFAULT_DB_PATH,
    deduplicate_news: bool = True,
) -> dict[str, object]:
    """Compute point-in-time daily features and T+1 Open -> T+5 Close targets."""
    init_db(db_path)

    with get_connection(db_path) as conn:
        # Exclude pre-listing anomalies using official NSE listed_date
        mkt_df = pd.read_sql_query(
            """
            SELECT m.date, m.ticker, m.open, m.high, m.low, m.close, m.adj_close, m.volume, i.sector
            FROM market_daily m
            JOIN instruments i ON i.ticker = m.ticker
            LEFT JOIN instrument_lifecycle l ON l.ticker = m.ticker
            WHERE m.date >= COALESCE(l.listed_date, '1900-01-01')
              AND m.close > 0
            ORDER BY m.ticker, m.date;
            """,
            conn,
        )
        macro_df = pd.read_sql_query(
            "SELECT date, symbol, close, pct_change FROM macro_daily ORDER BY date;",
            conn,
        )

        cluster_filter = "AND e.is_cluster_rep = 1" if deduplicate_news else ""
        news_raw_rows = conn.execute(
            f"""
            SELECT
                e.id AS event_id,
                COALESCE(e.available_at_utc, e.published_at) AS available_at_utc,
                e.pillar,
                e.event_scope,
                e.headline,
                l.ticker,
                l.link_type,
                l.polarity,
                l.impact_weight,
                l.surprise_score
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE 1=1 {cluster_filter}
            ORDER BY available_at_utc ASC, CASE WHEN l.link_type = 'direct' THEN 0 ELSE 1 END;
            """
        ).fetchall()

        portfolio_set = {
            r["ticker"]
            for r in conn.execute("SELECT ticker FROM portfolio_holdings;").fetchall()
        }
        fno_map = {
            r["ticker"]: int(r["is_fno"])
            for r in conn.execute("SELECT ticker, is_fno FROM instruments;").fetchall()
        }

    if mkt_df.empty:
        return {"rows_written": 0}

    # Build global trading calendar & 08:45 IST (T+1) feature cutoffs
    trading_dates = sorted(mkt_df["date"].unique().tolist())
    date_to_cutoff: dict[str, str] = {}
    for idx, d in enumerate(trading_dates):
        exec_d = trading_dates[idx + 1] if idx + 1 < len(trading_dates) else _next_weekday(d)
        date_to_cutoff[d] = premarket_cutoff_utc(exec_d)

    # Point-in-time macro join (available_at_utc <= feature_cutoff_utc)
    cutoff_list = [date_to_cutoff[d] for d in trading_dates]
    macro_pit = align_point_in_time_macro(trading_dates, cutoff_list, macro_df)
    mkt_df = mkt_df.merge(macro_pit, on="date", how="left")

    # Map every deduplicated news link strictly to earliest decision date T with cutoff(T) >= available_at_utc
    sorted_cutoffs = [date_to_cutoff[d] for d in trading_dates]
    daily_news_scores: dict[tuple[str, str], float] = defaultdict(float)
    daily_news_counts: dict[tuple[str, str], int] = defaultdict(int)
    hl_map: dict[tuple[str, str], dict[str, list[dict[str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    hl_counts: dict[tuple[str, str], int] = defaultdict(int)

    for nr in news_raw_rows:
        avail_ts = nr["available_at_utc"]
        pos = bisect_left(sorted_cutoffs, avail_ts)
        if pos >= len(trading_dates):
            # News arrived after the latest decision cutoff -> cannot enter historical bars
            continue
        decision_date = trading_dates[pos]
        decision_cutoff = sorted_cutoffs[pos]
        assert_no_future_leakage([avail_ts], [decision_cutoff], context="news_join")

        key = (decision_date, nr["ticker"])
        score = float(nr["polarity"]) * float(nr["impact_weight"]) * float(nr["surprise_score"])
        daily_news_scores[key] += score
        daily_news_counts[key] += 1

        if hl_counts[key] < 8:
            hl_counts[key] += 1
            try:
                dt_ist = datetime.fromisoformat(avail_ts.replace("Z", "+00:00")).astimezone(IST)
                t_key = dt_ist.strftime("%H:%M IST")
            except ValueError:
                t_key = "00:00 IST"
            hl_map[key][t_key].append(
                {
                    "pillar": nr["pillar"],
                    "scope": nr["event_scope"],
                    "type": nr["link_type"],
                    "pol": nr["polarity"],
                    "headline": nr["headline"][:140],
                }
            )

    mkt_df = mkt_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    keys = list(zip(mkt_df["date"], mkt_df["ticker"]))
    mkt_df["daily_news_score"] = [daily_news_scores.get(k, 0.0) for k in keys]
    mkt_df["daily_news_count"] = [daily_news_counts.get(k, 0) for k in keys]
    hl_json_lookup = {k: json.dumps(dict(v), ensure_ascii=False) for k, v in hl_map.items()}
    mkt_df["headlines_by_time"] = [hl_json_lookup.get(k) for k in keys]

    # Per-ticker technicals (strictly backward-looking up to T close)
    grouped = mkt_df.groupby("ticker", group_keys=False)
    mkt_df["ret_1d"] = grouped["close"].pct_change() * 100.0
    mkt_df["ret_5d"] = grouped["close"].pct_change(5) * 100.0
    mkt_df["vol_20d"] = grouped["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    mkt_df["vol_avg_20d"] = grouped["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    mkt_df["rvol_20d"] = mkt_df["volume"] / mkt_df["vol_avg_20d"].replace(0.0, np.nan)
    mkt_df["rsi_14"] = grouped["close"].transform(_compute_rsi)

    # Moving averages & overhead supply
    sma20 = grouped["close"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    sma50 = grouped["close"].transform(lambda s: s.rolling(50, min_periods=20).mean())
    sma200 = grouped["close"].transform(lambda s: s.rolling(200, min_periods=50).mean())
    high_20d = grouped["high"].transform(lambda s: s.rolling(20, min_periods=5).max())
    high_252d = grouped["high"].transform(lambda s: s.rolling(252, min_periods=20).max())

    mkt_df["dist_sma20_pct"] = ((mkt_df["close"] / sma20) - 1.0) * 100.0
    mkt_df["dist_sma50_pct"] = ((mkt_df["close"] / sma50) - 1.0) * 100.0
    mkt_df["dist_sma200_pct"] = ((mkt_df["close"] / sma200) - 1.0) * 100.0
    mkt_df["dist_high_20d_pct"] = ((mkt_df["close"] / high_20d) - 1.0) * 100.0
    mkt_df["dist_high_252d_pct"] = ((mkt_df["close"] / high_252d) - 1.0) * 100.0

    candle_rng = (mkt_df["high"] - mkt_df["low"]).replace(0.0, np.nan)
    top_body = np.maximum(mkt_df["open"], mkt_df["close"])
    bot_body = np.minimum(mkt_df["open"], mkt_df["close"])
    mkt_df["upper_wick_pct"] = ((mkt_df["high"] - top_body) / candle_rng).fillna(0.0).clip(0.0, 1.0)
    mkt_df["lower_wick_pct"] = ((bot_body - mkt_df["low"]) / candle_rng).fillna(0.0).clip(0.0, 1.0)
    mkt_df["body_pct"] = ((mkt_df["close"] - mkt_df["open"]) / candle_rng).fillna(0.0).clip(-1.0, 1.0)

    mkt_df["sma20_vs_sma50_pct"] = ((sma20 / sma50) - 1.0) * 100.0
    prev_close = grouped["close"].shift(1)
    tr = pd.concat(
        [
            mkt_df["high"] - mkt_df["low"],
            (mkt_df["high"] - prev_close).abs(),
            (mkt_df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.groupby(mkt_df["ticker"]).transform(lambda s: s.rolling(14, min_periods=5).mean())
    mkt_df["atr_14_pct"] = (atr_14 / mkt_df["close"].replace(0.0, np.nan)) * 100.0

    mkt_df["sector"] = mkt_df["sector"].fillna("Other")
    sector_avg_5d = mkt_df.groupby(["date", "sector"])["ret_5d"].transform("mean")
    mkt_df["sector_rel_ret_5d"] = mkt_df["ret_5d"] - sector_avg_5d

    adj_ret_1d = grouped["adj_close"].pct_change()
    raw_ret_1d = grouped["close"].pct_change()
    mkt_df["div_adj_flag"] = ((adj_ret_1d - raw_ret_1d).abs() > 0.002).fillna(False).astype(int)

    # Rolling 60-day Beta vs Nifty 50 (strictly backward-looking using point-in-time nifty_ret_1d)
    nifty_var_60 = mkt_df.groupby("ticker")["nifty_ret_1d"].transform(
        lambda s: s.rolling(60, min_periods=20).var()
    )
    cov_list = []
    for _, grp in mkt_df.groupby("ticker", sort=False):
        cov = grp["ret_1d"].rolling(60, min_periods=20).cov(grp["nifty_ret_1d"])
        cov_list.append(cov)
    cov_series = pd.concat(cov_list).sort_index()
    beta_60 = (cov_series / nifty_var_60.replace(0.0, np.nan)).clip(-3.0, 4.0).fillna(1.0)
    mkt_df["abnormal_return_1d"] = mkt_df["ret_1d"] - beta_60 * mkt_df["nifty_ret_1d"].fillna(0.0)

    # Decayed news scores (1d, 3d, 7d) + News x MA interactions
    mkt_df["news_score_1d"] = mkt_df["daily_news_score"]
    mkt_df["news_score_3d"] = grouped["daily_news_score"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    mkt_df["news_score_7d"] = grouped["daily_news_score"].transform(
        lambda s: s.ewm(halflife=2.5, min_periods=1).mean() * 3.0
    )
    mkt_df["news_count_3d"] = grouped["daily_news_count"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    ).astype(int)
    mkt_df["news_x_sma20"] = mkt_df["news_score_7d"] * mkt_df["dist_sma20_pct"].fillna(0.0)
    mkt_df["news_x_sma50"] = mkt_df["news_score_7d"] * mkt_df["dist_sma50_pct"].fillna(0.0)

    # Executable 5-day targets: T+1 Open -> T+5 Close
    tgt_df = _compute_tp_sl_and_excursions(mkt_df)
    for col in tgt_df.columns:
        mkt_df[col] = tgt_df[col]

    # Cross-sectional T+1 Open -> T+5 Close universe benchmark return for aligned fwd_ar_5d
    mkt_fwd_median = mkt_df.groupby("date")["fwd_abs_ret_5d"].transform("median")
    mkt_df["fwd_ar_5d"] = mkt_df["fwd_abs_ret_5d"] - mkt_fwd_median
    mkt_df["fwd_ret_5d"] = mkt_df["fwd_abs_ret_5d"]  # Keep column aligned with T+1 Open -> T+5 Close

    mkt_df["feature_cutoff_utc"] = mkt_df["date"].map(date_to_cutoff)
    mkt_df["in_portfolio"] = mkt_df["ticker"].isin(portfolio_set).astype(int)
    mkt_df["is_fno"] = mkt_df["ticker"].map(lambda t: fno_map.get(t, 0)).astype(int)

    cols = [
        "date", "ticker", "close", "ret_1d", "ret_5d", "abnormal_return_1d",
        "fwd_ret_5d", "vol_20d", "rvol_20d", "rsi_14",
        "dist_sma20_pct", "dist_sma50_pct", "dist_sma200_pct",
        "dist_high_20d_pct", "dist_high_252d_pct",
        "upper_wick_pct", "lower_wick_pct", "body_pct",
        "sma20_vs_sma50_pct", "atr_14_pct", "sector_rel_ret_5d",
        "news_x_sma20", "news_x_sma50", "div_adj_flag",
        "nifty_ret_1d", "india_vix", "brent_ret_1d", "usdinr_ret_1d", "gold_ret_1d",
        "news_score_1d", "news_score_3d", "news_score_7d", "news_count_3d",
        "headlines_by_time", "feature_cutoff_utc", "execution_date", "label_end_date",
        "entry_open_t1", "fwd_abs_ret_5d", "fwd_ar_5d", "mae_5d", "mfe_5d", "tp_before_sl",
        "in_portfolio", "is_fno",
    ]

    out_df = mkt_df[cols].replace([np.inf, -np.inf], np.nan)
    records = [
        tuple(None if pd.isna(v) else v for v in row)
        for row in out_df.itertuples(index=False, name=None)
    ]

    placeholders = ",".join(["?"] * len(cols))
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols[2:])
    upsert_sql = f"""
    INSERT INTO daily_features ({','.join(cols)})
    VALUES ({placeholders})
    ON CONFLICT(date, ticker) DO UPDATE SET {updates};
    """

    with get_connection(db_path) as conn:
        # Remove any stale pre-listing rows that existed in daily_features from V0
        conn.execute("DELETE FROM daily_features;")
        conn.executemany(upsert_sql, records)
        total = conn.execute("SELECT COUNT(*) FROM daily_features;").fetchone()[0]
        latest_date = conn.execute("SELECT MAX(date) FROM daily_features;").fetchone()[0]

    return {
        "rows_written": len(records),
        "total_rows_in_db": total,
        "latest_date": latest_date,
    }


if __name__ == "__main__":
    stats = build_daily_features()
    print("Point-in-time daily_features build complete:", stats)
