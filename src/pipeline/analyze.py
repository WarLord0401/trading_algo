"""Unified 2-Model Query & Decision Engine (Single Stock, Best to Hold, Portfolio Risks, Intraday).

Usage examples:
    python -m src.pipeline.analyze --ticker TATASTEEL
    python -m src.pipeline.analyze --mode hold
    python -m src.pipeline.analyze --mode portfolio
    python -m src.pipeline.analyze --mode intraday
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection

MODELS_DIR = PROJECT_ROOT / "models"


def _load_daily_model():
    path = MODELS_DIR / "lgbm_daily_swing.joblib"
    if not path.exists():
        raise SystemExit(f"Model not found at {path}. Run train_lgbm.py or tune_model.py first.")
    return joblib.load(path)


def _score_daily_df(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    feats = bundle["features"]
    model = bundle["model"]
    work = df.copy()
    work["rvol_20d"] = work["rvol_20d"].clip(lower=0.0, upper=10.0)
    valid = work.dropna(subset=feats).copy()
    if valid.empty:
        return valid
    probs = model.predict_proba(valid[feats])
    valid["p_fall"] = probs[:, 0]
    valid["p_neutral"] = probs[:, 1]
    valid["p_rise"] = probs[:, 2]
    return valid


def analyze_single_ticker(ticker: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    ticker = ticker.strip().upper()
    bundle = _load_daily_model()

    with get_connection(db_path) as conn:
        inst = conn.execute("SELECT * FROM instruments WHERE ticker = ?;", (ticker,)).fetchone()
        if not inst:
            print(f"Ticker '{ticker}' not found in instruments table.")
            return

        port = conn.execute("SELECT * FROM portfolio_holdings WHERE ticker = ?;", (ticker,)).fetchone()
        latest_df = pd.read_sql_query(
            "SELECT * FROM daily_features WHERE ticker = ? ORDER BY date DESC LIMIT 1;",
            conn,
            params=(ticker,),
        )
        intra_df = pd.read_sql_query(
            "SELECT * FROM intraday_15m_features WHERE ticker = ? ORDER BY timestamp DESC LIMIT 1;",
            conn,
            params=(ticker,),
        )
        news_rows = conn.execute(
            """
            SELECT e.published_at, e.pillar, l.link_type, l.polarity, e.headline
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE l.ticker = ?
            ORDER BY e.published_at DESC, CASE WHEN l.link_type = 'direct' THEN 0 ELSE 1 END
            LIMIT 6;
            """,
            (ticker,),
        ).fetchall()

    print(f"=== STOCK ANALYSIS: {ticker} ({inst['company_name']}) ===")
    print(f"Sector: {inst['sector'] or '-'} | Series: {inst['series']} | F&O Shortable: {'YES' if inst['is_fno'] else 'NO (Cash/Intraday only)'}")

    if port:
        cls_val = float(latest_df["close"].iloc[0]) if not latest_df.empty else 0.0
        pnl = ((cls_val - port["avg_buy_price"]) / port["avg_buy_price"] * 100.0) if port["avg_buy_price"] else 0.0
        print(f"Portfolio: HELD | Qty={port['qty']:g} | AvgBuy=₹{port['avg_buy_price']:.2f} | Last=₹{cls_val:.2f} ({pnl:+.2f}%)")
    else:
        print("Portfolio: NOT HELD (Candidate for Rise / Intraday)")

    if not latest_df.empty:
        scored = _score_daily_df(latest_df, bundle)
        r = latest_df.iloc[0]
        print(f"\n[Model 2 - Daily Trend as of {r['date']}]")
        print(f"  Close=₹{r['close']:.2f} | 1d={r['ret_1d']:+.2f}% | 5d={r['ret_5d']:+.2f}% | AR1d={r['abnormal_return_1d']:+.2f}% | RSI14={r['rsi_14']:.1f} | RVOL={r['rvol_20d']:.2f}")
        if not scored.empty:
            sr = scored.iloc[0]
            print(f"  Probabilities -> P(Rise)={sr['p_rise']:.1%} | P(Neutral)={sr['p_neutral']:.1%} | P(Fall)={sr['p_fall']:.1%}")
            if port:
                verdict = "SHORT / EXIT RISK" if (sr["p_fall"] >= 0.45 or r["news_score_7d"] < -0.2) else "HOLD / OK"
            else:
                verdict = "STRONG BUY CANDIDATE" if sr["p_rise"] >= 0.55 else ("WATCHLIST" if sr["p_rise"] >= 0.45 else "NEUTRAL / SKIP")
            print(f"  Verdict: {verdict}")

    if not intra_df.empty:
        ir = intra_df.iloc[0]
        print(f"\n[Intraday 15m State as of {ir['timestamp']}]")
        print(f"  Gap={ir['overnight_gap_pct']:+.2f}% | FromOpen={ir['ret_from_open_pct']:+.2f}% | Last15m={ir['ret_last_15m']:+.2f}% | VWAP Dev={ir['vwap_dev_pct']:+.2f}% | RVOL15m={ir['rvol_15m']:.2f}")

    print("\n[Model 1 - Recent Linked News]")
    if not news_rows:
        print("  No recent linked headlines.")
    for nr in news_rows:
        print(f"  [{nr['published_at'][:16]}] ({nr['pillar']} / {nr['link_type']} / pol={nr['polarity']:+.2f}) {nr['headline']}")


def analyze_mode(mode: str, top_n: int = 15, db_path: Path = DEFAULT_DB_PATH) -> None:
    bundle = _load_daily_model()
    with get_connection(db_path) as conn:
        latest_date = conn.execute("SELECT MAX(date) FROM daily_features;").fetchone()[0]
        df = pd.read_sql_query(
            """
            SELECT f.*, i.company_name, i.sector
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.date = ?;
            """,
            conn,
            params=(latest_date,),
        )

        if mode == "intraday":
            latest_ts = conn.execute("SELECT MAX(timestamp) FROM intraday_15m_features;").fetchone()[0]
            idf = pd.read_sql_query(
                """
                SELECT * FROM intraday_15m_features
                WHERE timestamp = ? AND (rvol_15m >= 2.0 OR ABS(news_score_last_60m) > 0 OR has_direct_news = 1)
                ORDER BY rvol_15m DESC
                LIMIT ?;
                """,
                conn,
                params=(latest_ts, top_n),
            )
            print(f"=== INTRADAY 15m CATALYST & VOLUME MOVERS (as of {latest_ts}) ===")
            for _, r in idf.iterrows():
                print(
                    f"  {r['ticker']:11s} | Cls=₹{r['close']:8.2f} | Gap={r['overnight_gap_pct']:+5.2f}% | "
                    f"15m={r['ret_last_15m']:+5.2f}% | VWAP={r['vwap_dev_pct']:+5.2f}% | "
                    f"RVOL15m={r['rvol_15m']:4.2f} | News60m={r['news_score_last_60m']:+5.2f} | FnO={r['is_fno']}"
                )
            return

    scored = _score_daily_df(df, bundle)
    if mode == "hold":
        cand = scored[(scored["in_portfolio"] == 0) & (scored["rsi_14"] < 75)].sort_values("p_rise", ascending=False).head(top_n)
        print(f"=== BEST NON-PORTFOLIO STOCKS TO START HOLDING (Model 2 P(Rise), as of {latest_date}) ===")
        for _, r in cand.iterrows():
            print(
                f"  {r['ticker']:12s} | Cls=₹{r['close']:8.2f} | P(Rise)={r['p_rise']:5.1%} | P(Fall)={r['p_fall']:5.1%} | "
                f"5d={r['ret_5d']:+6.2f}% | RSI={r['rsi_14']:4.1f} | News7d={r['news_score_7d']:+5.2f} | {r['sector'] or '-'}"
            )
    elif mode == "portfolio":
        port = scored[scored["in_portfolio"] == 1].sort_values("p_fall", ascending=False)
        print(f"=== YOUR PORTFOLIO: SHORT / EXIT RISK RANKING (as of {latest_date}) ===")
        for _, r in port.iterrows():
            short_type = "F&O Shortable" if r["is_fno"] == 1 else "Exit/MIS Only"
            print(
                f"  {r['ticker']:11s} | Cls=₹{r['close']:7.2f} | P(Fall)={r['p_fall']:5.1%} | P(Rise)={r['p_rise']:5.1%} | "
                f"News7d={r['news_score_7d']:+5.2f} | RSI={r['rsi_14']:4.1f} | {short_type}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 2-Model Stock Analyzer.")
    parser.add_argument("--ticker", type=str, default=None, help="Inspect a single NSE ticker")
    parser.add_argument("--mode", choices=["hold", "portfolio", "intraday"], default="hold")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    if args.ticker:
        analyze_single_ticker(args.ticker)
    else:
        analyze_mode(args.mode, top_n=args.top)


if __name__ == "__main__":
    main()
