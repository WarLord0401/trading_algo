"""Build 60-day 15-minute sequence features (yesterday context + today intraday log + 15m news)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db

IST = timezone(timedelta(hours=5, minutes=30))


def _ceil_15m_utc(published_at: str) -> str | None:
    """Snap UTC ISO timestamp forward to the next 15-minute bar boundary in UTC."""
    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None
    minute_ceil = ((dt.minute + 14) // 15) * 15
    if minute_ceil == 60:
        dt = dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        dt = dt.replace(minute=minute_ceil, second=0, microsecond=0)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_intraday_15m_features(db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Populate intraday_15m_features for the 60-day 15-minute dataset."""
    init_db(db_path)

    with get_connection(db_path) as conn:
        intra_df = pd.read_sql_query(
            "SELECT timestamp, ticker, open, high, low, close, volume FROM intraday_15m ORDER BY ticker, timestamp;",
            conn,
        )
        if intra_df.empty:
            return {"rows_written": 0}

        min_date = intra_df["timestamp"].min()[:10]
        daily_df = pd.read_sql_query(
            """
            SELECT date, ticker, close AS day_close, ret_1d, rsi_14, in_portfolio, is_fno
            FROM daily_features
            WHERE date >= date(?, '-10 days')
            ORDER BY ticker, date;
            """,
            conn,
            params=(min_date,),
        )
        news_rows = conn.execute(
            """
            SELECT
                e.published_at,
                e.pillar,
                e.headline,
                l.ticker,
                l.link_type,
                l.polarity,
                l.impact_weight,
                l.surprise_score
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE e.published_at >= ?
            ORDER BY e.published_at;
            """,
            (min_date,),
        ).fetchall()

    # Map UTC timestamp -> IST date
    ts_utc = pd.to_datetime(intra_df["timestamp"], utc=True)
    ts_ist = ts_utc.dt.tz_convert("Asia/Kolkata")
    intra_df["date"] = ts_ist.dt.strftime("%Y-%m-%d")

    # Yesterday's daily context (shifted 1 trading day per ticker)
    daily_df = daily_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    dg = daily_df.groupby("ticker", group_keys=False)
    daily_df["prev_close"] = dg["day_close"].shift(1)
    daily_df["prev_day_ret"] = dg["ret_1d"].shift(1)
    daily_df["prev_day_rsi_14"] = dg["rsi_14"].shift(1)

    intra_df = intra_df.merge(
        daily_df[["date", "ticker", "prev_close", "prev_day_ret", "prev_day_rsi_14", "in_portfolio", "is_fno"]],
        on=["date", "ticker"],
        how="left",
    )
    intra_df["in_portfolio"] = intra_df["in_portfolio"].fillna(0).astype(int)
    intra_df["is_fno"] = intra_df["is_fno"].fillna(0).astype(int)

    # Intraday trend log (grouped by ticker + date)
    intra_df = intra_df.sort_values(["ticker", "timestamp"]).reset_index(drop=True)
    td_grp = intra_df.groupby(["ticker", "date"], group_keys=False)

    day_open = td_grp["open"].transform("first")
    intra_df["overnight_gap_pct"] = ((day_open / intra_df["prev_close"]) - 1.0) * 100.0
    intra_df["ret_from_open_pct"] = ((intra_df["close"] / day_open) - 1.0) * 100.0

    # Cumulative intraday VWAP
    vol_clean = intra_df["volume"].fillna(0.0).clip(lower=0.0)
    pv = intra_df["close"] * vol_clean
    cum_pv = pv.groupby([intra_df["ticker"], intra_df["date"]]).cumsum()
    cum_v = vol_clean.groupby([intra_df["ticker"], intra_df["date"]]).cumsum()
    vwap = cum_pv / cum_v.replace(0.0, np.nan)
    intra_df["vwap_dev_pct"] = ((intra_df["close"] / vwap) - 1.0) * 100.0

    # Short-term 15m/30m/60m momentum (strictly within same trading day) & RVOL
    t_grp = intra_df.groupby("ticker", group_keys=False)
    intra_df["ret_last_15m"] = td_grp["close"].pct_change(1) * 100.0
    intra_df["ret_last_30m"] = td_grp["close"].pct_change(2) * 100.0
    intra_df["ret_last_60m"] = td_grp["close"].pct_change(4) * 100.0

    vol_ma_20 = t_grp["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    intra_df["rvol_15m"] = intra_df["volume"] / vol_ma_20.replace(0.0, np.nan)

    # Forward targets within same day (avoid overnight jump contamination in 15m/45m targets)
    intra_df["fwd_ret_15m"] = ((td_grp["close"].shift(-1) / intra_df["close"]) - 1.0) * 100.0
    intra_df["fwd_ret_45m"] = ((td_grp["close"].shift(-3) / intra_df["close"]) - 1.0) * 100.0

    # Align news events to next 15m bar
    bar_scores: dict[tuple[str, str], float] = defaultdict(float)
    bar_counts: dict[tuple[str, str], int] = defaultdict(int)
    bar_direct: dict[tuple[str, str], int] = defaultdict(int)
    bar_headlines: dict[tuple[str, str], dict[str, list[dict[str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for r in news_rows:
        bar_ts = _ceil_15m_utc(r["published_at"])
        if not bar_ts:
            continue
        key = (bar_ts, r["ticker"])
        score = float(r["polarity"]) * float(r["impact_weight"]) * float(r["surprise_score"])
        bar_scores[key] += score
        bar_counts[key] += 1
        if r["link_type"] == "direct":
            bar_direct[key] = 1
        if len(bar_headlines[key]) < 5:
            try:
                t_ist = datetime.fromisoformat(r["published_at"].replace("Z", "+00:00")).astimezone(IST).strftime("%H:%M IST")
            except ValueError:
                t_ist = "00:00 IST"
            bar_headlines[key][t_ist].append(
                {"pillar": r["pillar"], "type": r["link_type"], "pol": r["polarity"], "headline": r["headline"][:120]}
            )

    keys = list(zip(intra_df["timestamp"], intra_df["ticker"]))
    intra_df["news_score_this_15m"] = [round(bar_scores.get(k, 0.0), 4) for k in keys]
    intra_df["_bar_news_cnt"] = [bar_counts.get(k, 0) for k in keys]
    intra_df["has_direct_news"] = [bar_direct.get(k, 0) for k in keys]
    hl_lookup = {k: json.dumps(dict(v), ensure_ascii=False) for k, v in bar_headlines.items()}
    intra_df["headlines_json"] = [hl_lookup.get(k) for k in keys]

    intra_df["news_score_prev_15m"] = td_grp["news_score_this_15m"].shift(1).fillna(0.0)
    intra_df["news_score_last_60m"] = td_grp["news_score_this_15m"].transform(
        lambda s: s.rolling(4, min_periods=1).sum()
    )
    intra_df["news_count_today"] = td_grp["_bar_news_cnt"].cumsum().astype(int)

    cols = [
        "timestamp", "date", "ticker", "close",
        "prev_day_ret", "prev_day_rsi_14", "overnight_gap_pct",
        "ret_from_open_pct", "ret_last_15m", "ret_last_30m", "ret_last_60m",
        "vwap_dev_pct", "rvol_15m",
        "news_score_this_15m", "news_score_prev_15m", "news_score_last_60m",
        "news_count_today", "has_direct_news", "headlines_json",
        "fwd_ret_15m", "fwd_ret_45m", "in_portfolio", "is_fno",
    ]
    out_df = intra_df[cols].replace([np.inf, -np.inf], np.nan)
    records = [
        tuple(None if pd.isna(v) else v for v in row)
        for row in out_df.itertuples(index=False, name=None)
    ]

    upsert_sql = """
    INSERT INTO intraday_15m_features (
        timestamp, date, ticker, close,
        prev_day_ret, prev_day_rsi_14, overnight_gap_pct,
        ret_from_open_pct, ret_last_15m, ret_last_30m, ret_last_60m,
        vwap_dev_pct, rvol_15m,
        news_score_this_15m, news_score_prev_15m, news_score_last_60m,
        news_count_today, has_direct_news, headlines_json,
        fwd_ret_15m, fwd_ret_45m, in_portfolio, is_fno
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(timestamp, ticker) DO UPDATE SET
        close = excluded.close,
        prev_day_ret = excluded.prev_day_ret,
        prev_day_rsi_14 = excluded.prev_day_rsi_14,
        overnight_gap_pct = excluded.overnight_gap_pct,
        ret_from_open_pct = excluded.ret_from_open_pct,
        ret_last_15m = excluded.ret_last_15m,
        ret_last_30m = excluded.ret_last_30m,
        ret_last_60m = excluded.ret_last_60m,
        vwap_dev_pct = excluded.vwap_dev_pct,
        rvol_15m = excluded.rvol_15m,
        news_score_this_15m = excluded.news_score_this_15m,
        news_score_prev_15m = excluded.news_score_prev_15m,
        news_score_last_60m = excluded.news_score_last_60m,
        news_count_today = excluded.news_count_today,
        has_direct_news = excluded.has_direct_news,
        headlines_json = excluded.headlines_json,
        fwd_ret_15m = excluded.fwd_ret_15m,
        fwd_ret_45m = excluded.fwd_ret_45m,
        in_portfolio = excluded.in_portfolio,
        is_fno = excluded.is_fno;
    """

    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, records)
        total = conn.execute("SELECT COUNT(*) FROM intraday_15m_features;").fetchone()[0]
        bars_with_news = conn.execute(
            "SELECT COUNT(*) FROM intraday_15m_features WHERE headlines_json IS NOT NULL;"
        ).fetchone()[0]

    return {
        "rows_written": len(records),
        "total_rows_in_db": total,
        "bars_with_news": bars_with_news,
    }


if __name__ == "__main__":
    stats = build_intraday_15m_features()
    print("intraday_15m_features build complete:", stats)
