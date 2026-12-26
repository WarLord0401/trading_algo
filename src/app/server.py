"""Dynamic local web server with pre-loaded FinBERT + Live Refresh endpoint.

Run:
    python -m src.app.server
Then open: http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.ingest.market_data import _clean_float, _clean_int
from src.ingest.news_scraper import scrape_rss_feeds
from src.pipeline.map_news_to_stocks import (
    CRUDE_RE,
    DEFENSE_RE,
    EXTRA_ALIASES,
    GOLD_RE,
    MACRO_LINK_SCALE,
    PERSONAL_FINANCE_NOISE_RE,
    PLI_RE,
    RATE_RE,
    SILVER_RE,
    USD_EXPORT_RE,
    compute_effective_trade_date,
)

APP_DIR = Path(__file__).resolve().parent
AUDITED_MODEL_PATH = PROJECT_ROOT / "baselines" / "v0_9" / "v0_9_full.joblib"
LEGACY_MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_daily_swing.joblib"
MODEL_PATH = AUDITED_MODEL_PATH if AUDITED_MODEL_PATH.exists() else LEGACY_MODEL_PATH
NIFTY50_CACHE = PROJECT_ROOT / "data" / "raw" / "ind_nifty50list.csv"
IST = timezone(timedelta(hours=5, minutes=30))

HORIZON_DAYS = {
    "1D": 1,
    "5D": 5,
    "1M": 20,
}

# Load Trend Model once at startup
_BUNDLE = joblib.load(MODEL_PATH)
_MODEL = _BUNDLE["model"]
_FEATURES = _BUNDLE.get("feature_cols") or _BUNDLE["features"]

# Cached FinBERT (loaded once on startup or first live refresh)
_FINBERT_CACHE: dict[str, object] = {}


def _get_finbert():
    if "model" not in _FINBERT_CACHE:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print("[Server] Loading ProsusAI/finbert into memory (one-time)...")
        tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        mdl.eval()
        _FINBERT_CACHE["tokenizer"] = tok
        _FINBERT_CACHE["model"] = mdl
        _FINBERT_CACHE["torch"] = torch
        print("[Server] FinBERT ready in memory.")
    return _FINBERT_CACHE["tokenizer"], _FINBERT_CACHE["model"], _FINBERT_CACHE["torch"]


def _score_texts_finbert(headlines: list[str]) -> list[tuple[float, float]]:
    if not headlines:
        return []
    tok, mdl, torch = _get_finbert()
    results: list[tuple[float, float]] = []
    with torch.no_grad():
        for i in range(0, len(headlines), 64):
            batch = headlines[i : i + 64]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            probs = torch.softmax(mdl(**enc).logits, dim=-1).cpu().numpy()
            for p_pos, p_neg, _ in probs:
                results.append((round(float(p_pos - p_neg), 4), round(float(max(p_pos, p_neg)), 4)))
    return results


def _get_nifty50_set() -> set[str]:
    if not NIFTY50_CACHE.exists():
        try:
            import requests

            r = requests.get(
                "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15,
            )
            r.raise_for_status()
            NIFTY50_CACHE.parent.mkdir(parents=True, exist_ok=True)
            NIFTY50_CACHE.write_text(r.text, encoding="utf-8")
        except Exception:
            return set()
    df = pd.read_csv(NIFTY50_CACHE)
    df.columns = [c.strip() for c in df.columns]
    return set(df["Symbol"].astype(str).str.strip().str.upper())


def _ingest_and_score_new_news(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Scrape RSS feeds, score ONLY brand-new headlines with FinBERT, and link them."""
    with get_connection(db_path) as conn:
        max_id_row = conn.execute("SELECT COALESCE(MAX(id), 0) AS mid FROM events_log;").fetchone()
        prev_max_id = int(max_id_row["mid"])

    rss = scrape_rss_feeds(db_path)
    if rss["total_inserted"] == 0:
        return 0

    with get_connection(db_path) as conn:
        new_events = conn.execute(
            "SELECT id, published_at, headline, summary, tickers_mentioned FROM events_log WHERE id > ? ORDER BY id;",
            (prev_max_id,),
        ).fetchall()
        if not new_events:
            return 0

        trading_dates = [
            r["date"]
            for r in conn.execute("SELECT DISTINCT date FROM market_daily ORDER BY date;").fetchall()
        ]
        active_set = {
            r["ticker"]
            for r in conn.execute("SELECT ticker FROM instruments WHERE is_active = 1;").fetchall()
        }
        exp_rows = conn.execute(
            "SELECT ticker, crude_sensitivity, usd_export_pct, rate_sensitivity, policy_tags FROM entity_exposure;"
        ).fetchall()

        headlines = [ev["headline"] or "" for ev in new_events]
        scores = _score_texts_finbert(headlines)

        crude_s = [(r["ticker"], float(r["crude_sensitivity"])) for r in exp_rows if abs(float(r["crude_sensitivity"])) >= 0.5 and r["ticker"] in active_set]
        rate_s = [(r["ticker"], float(r["rate_sensitivity"])) for r in exp_rows if abs(float(r["rate_sensitivity"])) >= 0.5 and r["ticker"] in active_set]
        usd_s = [(r["ticker"], round(float(r["usd_export_pct"]) / 100.0, 2)) for r in exp_rows if float(r["usd_export_pct"]) >= 45.0 and r["ticker"] in active_set]
        def_s = [r["ticker"] for r in exp_rows if "Defense" in (r["policy_tags"] or "") and r["ticker"] in active_set]
        pli_s = [r["ticker"] for r in exp_rows if ("PLI" in (r["policy_tags"] or "") or "Electronics" in (r["policy_tags"] or "")) and r["ticker"] in active_set]
        gold_s = [r["ticker"] for r in exp_rows if "Gold" in (r["policy_tags"] or "") and r["ticker"] in active_set]
        silv_s = [r["ticker"] for r in exp_rows if "Silver" in (r["policy_tags"] or "") and r["ticker"] in active_set]

        links = []
        for ev, (pol, sur) in zip(new_events, scores):
            text = f"{ev['headline']} {ev['summary'] or ''}"
            trade_date = compute_effective_trade_date(ev["published_at"], trading_dates)
            direct_t = set()
            try:
                direct_t.update(t for t in json.loads(ev["tickers_mentioned"] or "[]") if t in active_set)
            except json.JSONDecodeError:
                pass
            for t, pat in EXTRA_ALIASES:
                if t in active_set and pat.search(text):
                    direct_t.add(t)
            for t in direct_t:
                links.append((ev["id"], t, "direct", 1.0, pol, sur, trade_date))

            routed: dict[str, float] = {}
            if not PERSONAL_FINANCE_NOISE_RE.search(text):
                if CRUDE_RE.search(text):
                    for t, w in crude_s:
                        routed[t] = w
                if RATE_RE.search(text):
                    for t, w in rate_s:
                        routed.setdefault(t, w)
                if USD_EXPORT_RE.search(text):
                    for t, w in usd_s:
                        routed.setdefault(t, w)
                if DEFENSE_RE.search(text):
                    for t in def_s:
                        routed.setdefault(t, 0.75)
                if PLI_RE.search(text):
                    for t in pli_s:
                        routed.setdefault(t, 0.75)
                if GOLD_RE.search(text):
                    for t in gold_s:
                        routed.setdefault(t, 0.80)
                if SILVER_RE.search(text):
                    for t in silv_s:
                        routed.setdefault(t, 0.80)

            for t, w in routed.items():
                if t not in direct_t:
                    links.append((ev["id"], t, "macro_exposure", round(w * MACRO_LINK_SCALE, 3), pol, sur, trade_date))

        if links:
            conn.executemany(
                """
                INSERT OR REPLACE INTO event_stock_links (
                    event_id, ticker, link_type, impact_weight, polarity, surprise_score, effective_trade_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                links,
            )
    return len(new_events)


def _live_refresh_predict(
    universe: str = "portfolio",
    min_prob: float = 0.45,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    """Pull new news (FinBERT) + live 15m prices and recompute today's live predictions."""
    t0 = time.perf_counter()
    new_news_cnt = _ingest_and_score_new_news(db_path)
    nifty50_set = _get_nifty50_set()

    with get_connection(db_path) as conn:
        latest_date = conn.execute("SELECT MAX(date) FROM daily_features;").fetchone()[0]
        where_extra = ""
        if universe == "portfolio":
            where_extra = "AND f.in_portfolio = 1"
        elif universe == "nifty50" and nifty50_set:
            syms = ",".join(f"'{s}'" for s in sorted(nifty50_set))
            where_extra = f"AND f.ticker IN ({syms})"

        df = pd.read_sql_query(
            f"""
            SELECT f.*, i.company_name, i.sector, i.yf_symbol
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.date = ? {where_extra};
            """,
            conn,
            params=(latest_date,),
        )

    if universe == "nifty500":
        # Keep top 50 active candidates by current model score before live 15m pull
        df["rvol_20d"] = df["rvol_20d"].clip(0.0, 10.0)
        v_pre = df.dropna(subset=_FEATURES).copy()
        p_pre = _MODEL.predict_proba(v_pre[_FEATURES])
        v_pre["_mx"] = np.maximum(p_pre[:, 0], p_pre[:, 2])
        df = v_pre.sort_values("_mx", ascending=False).head(50).drop(columns=["_mx"])

    yf_syms = df["yf_symbol"].tolist()
    raw = yf.download(
        tickers=yf_syms,
        period="2d",
        interval="15m",
        group_by="ticker",
        auto_adjust=False,
        threads=False,
        progress=False,
    )

    today_ist = datetime.now(IST).strftime("%Y-%m-%d")
    intra_upsert_rows = []
    live_bar_map: dict[str, dict] = {}

    for _, row in df.iterrows():
        t = row["ticker"]
        yf_sym = row["yf_symbol"]
        sub = raw[yf_sym].copy() if isinstance(raw.columns, pd.MultiIndex) and yf_sym in raw.columns.get_level_values(0) else (raw.copy() if len(yf_syms) == 1 else pd.DataFrame())
        if sub.empty or "Close" not in sub.columns:
            continue
        sub = sub.dropna(subset=["Close"])
        if sub.empty:
            continue

        idx_utc = pd.to_datetime(sub.index, utc=True)
        idx_ist = idx_utc.tz_convert("Asia/Kolkata")
        sub = sub.assign(
            ts_utc=idx_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            ist_date=idx_ist.strftime("%Y-%m-%d"),
            ist_time=idx_ist.strftime("%H:%M"),
        )
        for _, br in sub.iterrows():
            c_val = _clean_float(br.get("Close"))
            if c_val is not None:
                intra_upsert_rows.append(
                    (
                        br["ts_utc"],
                        t,
                        _clean_float(br.get("Open")),
                        _clean_float(br.get("High")),
                        _clean_float(br.get("Low")),
                        c_val,
                        _clean_int(br.get("Volume")),
                    )
                )

        t_bars = sub[sub["ist_date"] == today_ist]
        if t_bars.empty:
            last_date = sub["ist_date"].iloc[-1]
            t_bars = sub[sub["ist_date"] == last_date]

        if not t_bars.empty:
            d_open = float(t_bars["Open"].iloc[0])
            d_high = float(t_bars["High"].max())
            d_low = float(t_bars["Low"].min())
            d_close = float(t_bars["Close"].iloc[-1])
            rng = d_high - d_low
            live_bar_map[t] = {
                "open": d_open,
                "high": d_high,
                "low": d_low,
                "close": d_close,
                "times": t_bars["ist_time"].tolist(),
                "closes": [round(float(x), 2) for x in t_bars["Close"].tolist()],
                "last_bar": t_bars["ist_time"].iloc[-1],
                "bar_date": t_bars["ist_date"].iloc[-1],
                "upper_wick": (d_high - max(d_open, d_close)) / rng if rng > 0 else 0.0,
                "lower_wick": (min(d_open, d_close) - d_low) / rng if rng > 0 else 0.0,
                "body_pct": (d_close - d_open) / rng if rng > 0 else 0.0,
            }

    if intra_upsert_rows:
        with get_connection(db_path) as conn:
            conn.executemany(
                """
                INSERT INTO intraday_15m (timestamp, ticker, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(timestamp, ticker) DO UPDATE SET
                    open = excluded.open, high = excluded.high, low = excluded.low,
                    close = excluded.close, volume = excluded.volume;
                """,
                intra_upsert_rows,
            )

    # Refresh news links created today and inject into live feature rows
    tickers = df["ticker"].tolist()
    placeholders = ",".join(["?"] * len(tickers))
    with get_connection(db_path) as conn:
        today_news = pd.read_sql_query(
            f"""
            SELECT l.ticker, SUM(l.polarity * l.impact_weight * l.surprise_score) AS today_score, COUNT(*) AS cnt
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE l.ticker IN ({placeholders})
              AND e.published_at >= ?
            GROUP BY l.ticker;
            """,
            conn,
            params=(*tickers, f"{latest_date}T10:00:00Z"),
        )
        news_df = pd.read_sql_query(
            f"""
            SELECT l.ticker, e.published_at, l.link_type, l.polarity, e.headline
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE l.ticker IN ({placeholders})
            ORDER BY e.published_at DESC, CASE WHEN l.link_type = 'direct' THEN 0 ELSE 1 END
            LIMIT 250;
            """,
            conn,
            params=tickers,
        )

    df = df.merge(today_news, on="ticker", how="left")
    df["today_score"] = df["today_score"].fillna(0.0)
    df["cnt"] = df["cnt"].fillna(0).astype(int)

    # Update live candle, return & news features before re-running Model 2
    for idx, r in df.iterrows():
        t = r["ticker"]
        if t in live_bar_map:
            lb = live_bar_map[t]
            base_c = float(r["close"])
            if base_c > 0 and lb["bar_date"] != latest_date:
                live_ret = ((lb["close"] / base_c) - 1.0) * 100.0
                df.at[idx, "ret_1d"] = live_ret
                df.at[idx, "upper_wick_pct"] = lb["upper_wick"]
                df.at[idx, "lower_wick_pct"] = lb["lower_wick"]
                df.at[idx, "body_pct"] = lb["body_pct"]
        if float(r["today_score"]) != 0.0:
            df.at[idx, "news_score_1d"] = float(r["today_score"])
            df.at[idx, "news_score_3d"] = float(r["news_score_3d"]) + float(r["today_score"])
            df.at[idx, "news_score_7d"] = float(r["news_score_7d"]) + float(r["today_score"]) * 0.5
            df.at[idx, "news_count_3d"] = int(r["news_count_3d"]) + int(r["cnt"])
            df.at[idx, "news_x_sma20"] = df.at[idx, "news_score_7d"] * float(r["dist_sma20_pct"] or 0.0)
            df.at[idx, "news_x_sma50"] = df.at[idx, "news_score_7d"] * float(r["dist_sma50_pct"] or 0.0)

    df["rvol_20d"] = df["rvol_20d"].clip(0.0, 10.0)
    valid = df.dropna(subset=_FEATURES).copy()
    probs = _MODEL.predict_proba(valid[_FEATURES])
    valid["p_fall"] = probs[:, 0]
    valid["p_rise"] = probs[:, 2]

    records = []
    hits, calls, buys, shorts, buy_pnl, short_pnl = 0, 0, 0, 0, 0.0, 0.0

    for _, r in valid.sort_values("p_rise", ascending=False).iterrows():
        t = r["ticker"]
        base_c = float(r["close"])
        p_r, p_f = float(r["p_rise"]), float(r["p_fall"])
        if p_r >= min_prob and p_r > p_f:
            pred_dir = "BULLISH"
        elif p_f >= min_prob and p_f > p_r:
            pred_dir = "BEARISH"
        else:
            pred_dir = "NEUTRAL"

        lb = live_bar_map.get(t)
        end_c = lb["close"] if lb else base_c
        actual_pct = round(((end_c / base_c) - 1.0) * 100.0, 2) if (lb and base_c > 0) else 0.0
        times = lb["times"] if lb else [latest_date]
        closes = lb["closes"] if lb else [round(base_c, 2)]

        trade_pnl = 0.0
        status = "NEUTRAL"
        if pred_dir != "NEUTRAL" and lb:
            calls += 1
            hit = (pred_dir == "BULLISH" and actual_pct > 0) or (pred_dir == "BEARISH" and actual_pct < 0)
            if hit:
                hits += 1
            status = "HIT" if hit else "MISS"
            if pred_dir == "BULLISH":
                buys += 1
                trade_pnl = end_c - lb["open"]
                buy_pnl += trade_pnl
            else:
                shorts += 1
                trade_pnl = lb["open"] - end_c
                short_pnl += trade_pnl

        t_news = news_df[news_df["ticker"] == t].head(5)
        news_items = [
            {
                "time": nr["published_at"][:16],
                "type": nr["link_type"],
                "pol": round(float(nr["polarity"]), 2),
                "headline": nr["headline"],
            }
            for _, nr in t_news.iterrows()
        ]

        records.append(
            {
                "ticker": t,
                "sector": r["sector"] or "-",
                "in_portfolio": int(r["in_portfolio"]),
                "is_fno": int(r["is_fno"]),
                "base_close": round(base_c, 2),
                "end_close": round(end_c, 2),
                "actual_pct": actual_pct,
                "p_rise": round(p_r * 100.0, 1),
                "p_fall": round(p_f * 100.0, 1),
                "news_7d": round(float(r["news_score_7d"]), 2),
                "pred_dir": pred_dir,
                "trade_pnl": round(trade_pnl, 2),
                "status": status,
                "times": times,
                "closes": closes,
                "news": news_items,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "as_of_date": latest_date,
        "target_end_date": f"LIVE ({datetime.now(IST).strftime('%H:%M:%S IST')})",
        "horizon": "LIVE 15m",
        "is_future_outlook": False,
        "live_refresh": {
            "refreshed_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "elapsed_sec": elapsed,
            "new_headlines_scored": new_news_cnt,
        },
        "summary": {
            "hits": hits,
            "calls": calls,
            "hit_rate": round((hits / calls) * 100.0, 1) if calls else 0.0,
            "buys": buys,
            "buy_pnl": round(buy_pnl, 2),
            "shorts": shorts,
            "short_pnl": round(short_pnl, 2),
            "total_pnl": round(buy_pnl + short_pnl, 2),
        },
        "records": records,
    }


def _query_predictions(
    as_of_date: str,
    horizon: str = "5D",
    universe: str = "portfolio",
    min_prob: float = 0.45,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    h_days = HORIZON_DAYS.get(horizon, 5)
    nifty50_set = _get_nifty50_set()

    with get_connection(db_path) as conn:
        date_row = conn.execute(
            "SELECT MAX(date) AS d FROM daily_features WHERE date <= ?;",
            (as_of_date,),
        ).fetchone()
        eff_date = date_row["d"] if date_row and date_row["d"] else None
        if not eff_date:
            return {"error": f"No data available on or before {as_of_date}"}

        fwd_dates = [
            r["date"]
            for r in conn.execute(
                "SELECT DISTINCT date FROM daily_features WHERE date >= ? ORDER BY date LIMIT ?;",
                (eff_date, h_days + 1),
            ).fetchall()
        ]
        target_end_date = fwd_dates[-1] if len(fwd_dates) > 1 else None

        where_extra = ""
        if universe == "portfolio":
            where_extra = "AND f.in_portfolio = 1"
        elif universe == "nifty50" and nifty50_set:
            syms = ",".join(f"'{s}'" for s in sorted(nifty50_set))
            where_extra = f"AND f.ticker IN ({syms})"

        df = pd.read_sql_query(
            f"""
            SELECT f.*, i.company_name, i.sector
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.date = ? {where_extra};
            """,
            conn,
            params=(eff_date,),
        )
        if df.empty:
            return {"error": f"No rows found for {eff_date} ({universe})"}

        df["rvol_20d"] = df["rvol_20d"].clip(0.0, 10.0)
        valid = df.dropna(subset=_FEATURES).copy()
        if valid.empty:
            return {"error": "No valid feature rows after NaN filtering"}

        probs = _MODEL.predict_proba(valid[_FEATURES])
        valid["p_fall"] = probs[:, 0]
        valid["p_neutral"] = probs[:, 1]
        valid["p_rise"] = probs[:, 2]

        if universe == "nifty500":
            valid["max_dir"] = np.maximum(valid["p_rise"], valid["p_fall"])
            valid = valid.sort_values("max_dir", ascending=False).head(50)

        tickers = valid["ticker"].tolist()
        placeholders = ",".join(["?"] * len(tickers))

        use_15m = False
        traj_df = pd.DataFrame()
        if h_days == 1 and target_end_date:
            traj_df = pd.read_sql_query(
                f"""
                SELECT timestamp, ticker, open, close
                FROM intraday_15m
                WHERE ticker IN ({placeholders})
                  AND timestamp >= ? AND timestamp <= ?
                ORDER BY ticker, timestamp;
                """,
                conn,
                params=(*tickers, f"{target_end_date}T03:45:00Z", f"{target_end_date}T10:15:00Z"),
            )
            if not traj_df.empty:
                use_15m = True

        if not use_15m and target_end_date:
            traj_df = pd.read_sql_query(
                f"""
                SELECT date AS timestamp, ticker, open, close
                FROM market_daily
                WHERE ticker IN ({placeholders})
                  AND date >= ? AND date <= ?
                ORDER BY ticker, date;
                """,
                conn,
                params=(*tickers, eff_date, target_end_date),
            )

        news_df = pd.read_sql_query(
            f"""
            SELECT l.ticker, e.published_at, l.link_type, l.polarity, e.headline
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE l.ticker IN ({placeholders})
              AND l.effective_trade_date = ?
            ORDER BY CASE WHEN l.link_type = 'direct' THEN 0 ELSE 1 END, e.published_at DESC;
            """,
            conn,
            params=(*tickers, eff_date),
        )

    records = []
    hits, calls, buy_pnl, short_pnl, buys, shorts = 0, 0, 0.0, 0.0, 0, 0

    for _, r in valid.sort_values("p_rise", ascending=False).iterrows():
        t = r["ticker"]
        base_close = float(r["close"])
        p_rise = float(r["p_rise"])
        p_fall = float(r["p_fall"])

        if p_rise >= min_prob and p_rise > p_fall:
            pred_dir = "BULLISH"
        elif p_fall >= min_prob and p_fall > p_rise:
            pred_dir = "BEARISH"
        else:
            pred_dir = "NEUTRAL"

        t_traj = traj_df[traj_df["ticker"] == t] if not traj_df.empty else pd.DataFrame()
        actual_pct = None
        trade_pnl = 0.0
        status = "PENDING" if target_end_date is None else "NEUTRAL"

        if not t_traj.empty and len(t_traj) >= (1 if use_15m else 2):
            end_close = float(t_traj["close"].iloc[-1])
            entry_px = float(t_traj["open"].iloc[0]) if use_15m else base_close
            actual_pct = round(((end_close / base_close) - 1.0) * 100.0, 2)

            if pred_dir != "NEUTRAL":
                calls += 1
                is_hit = (pred_dir == "BULLISH" and actual_pct > 0) or (pred_dir == "BEARISH" and actual_pct < 0)
                if is_hit:
                    hits += 1
                status = "HIT" if is_hit else "MISS"
                if pred_dir == "BULLISH":
                    buys += 1
                    trade_pnl = end_close - entry_px
                    buy_pnl += trade_pnl
                else:
                    shorts += 1
                    trade_pnl = entry_px - end_close
                    short_pnl += trade_pnl

            if use_15m:
                times = pd.to_datetime(t_traj["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%H:%M").tolist()
            else:
                times = t_traj["timestamp"].tolist()
            closes = [round(float(x), 2) for x in t_traj["close"].tolist()]
        else:
            times = [eff_date]
            closes = [round(base_close, 2)]

        t_news = news_df[news_df["ticker"] == t].head(5)
        news_items = [
            {
                "time": nr["published_at"][:16],
                "type": nr["link_type"],
                "pol": round(float(nr["polarity"]), 2),
                "headline": nr["headline"],
            }
            for _, nr in t_news.iterrows()
        ]

        records.append(
            {
                "ticker": t,
                "sector": r["sector"] or "-",
                "in_portfolio": int(r["in_portfolio"]),
                "is_fno": int(r["is_fno"]),
                "base_close": round(base_close, 2),
                "end_close": closes[-1],
                "actual_pct": actual_pct,
                "p_rise": round(p_rise * 100.0, 1),
                "p_fall": round(p_fall * 100.0, 1),
                "news_7d": round(float(r["news_score_7d"]), 2),
                "pred_dir": pred_dir,
                "trade_pnl": round(trade_pnl, 2),
                "status": status,
                "times": times,
                "closes": closes,
                "news": news_items,
            }
        )

    return {
        "as_of_date": eff_date,
        "target_end_date": target_end_date,
        "horizon": horizon,
        "horizon_days": h_days,
        "is_future_outlook": target_end_date is None,
        "use_15m": use_15m,
        "summary": {
            "hits": hits,
            "calls": calls,
            "hit_rate": round((hits / calls) * 100.0, 1) if calls else 0.0,
            "buys": buys,
            "buy_pnl": round(buy_pnl, 2),
            "shorts": shorts,
            "short_pnl": round(short_pnl, 2),
            "total_pnl": round(buy_pnl + short_pnl, 2),
        },
        "records": records,
    }


class PredictorHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = (APP_DIR / "index.html").read_text(encoding="utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
            return

        if parsed.path == "/api/meta":
            with get_connection() as conn:
                min_d, max_d = conn.execute(
                    "SELECT MIN(date), MAX(date) FROM daily_features;"
                ).fetchone()
            self._send_json({"min_date": min_d, "max_date": max_d, "max_horizon": "1M (20 trading days)"})
            return

        if parsed.path == "/api/predict":
            qs = parse_qs(parsed.query)
            date_str = qs.get("date", ["2026-12-09"])[0]
            horizon = qs.get("horizon", ["5D"])[0]
            universe = qs.get("universe", ["portfolio"])[0]
            min_prob = float(qs.get("min_prob", ["0.45"])[0])
            self._send_json(_query_predictions(date_str, horizon, universe, min_prob))
            return

        if parsed.path == "/api/live_refresh":
            qs = parse_qs(parsed.query)
            universe = qs.get("universe", ["portfolio"])[0]
            min_prob = float(qs.get("min_prob", ["0.45"])[0])
            self._send_json(_live_refresh_predict(universe, min_prob))
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def _send_json(self, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    _get_finbert()  # Pre-load FinBERT once at startup so clicks are instant
    host, port = "127.0.0.1", 8765
    server = ThreadingHTTPServer((host, port), PredictorHandler)
    print(f"Dynamic Market Predictor (with Live FinBERT Refresh) running at: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
