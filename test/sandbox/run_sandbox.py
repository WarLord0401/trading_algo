"""Sandbox Replay Simulator: Dec 3, 2026 08:00 IST -> Dec 9, 2026 15:30 IST.

Clones data/market_intel.db frozen at 2026-12-02 into test/sandbox/sandbox.db,
then streams Dec 3-9 headlines & 15-minute stock bars chronologically without
touching the main database.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT

SANDBOX_DIR = Path(__file__).resolve().parent
SANDBOX_DB = SANDBOX_DIR / "sandbox.db"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_daily_swing.joblib"

IST = timezone(timedelta(hours=5, minutes=30))
SLIPPAGE_PCT = 0.15
STOP_LOSS_PCT = -2.0
TAKE_PROFIT_PCT = 5.0
POSITION_NOTIONAL_INR = 10000.0


def _ist_to_utc_iso(date_str: str, hhmm: str) -> str:
    dt_ist = datetime.strptime(f"{date_str} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    return dt_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def init_sandbox_db(source_db: Path = DEFAULT_DB_PATH, sandbox_db: Path = SANDBOX_DB) -> None:
    """Clone main DB and truncate all tables back to <= 2026-12-02 15:30 IST."""
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, sandbox_db)
    cutoff_utc = _ist_to_utc_iso("2026-12-02", "15:30")

    with sqlite3.connect(sandbox_db) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("DELETE FROM market_daily WHERE date > '2026-12-02';")
        conn.execute("DELETE FROM macro_daily WHERE date > '2026-12-02';")
        conn.execute("DELETE FROM daily_features WHERE date > '2026-12-02';")
        conn.execute("DELETE FROM intraday_15m WHERE timestamp > ?;", (cutoff_utc,))
        conn.execute("DELETE FROM intraday_15m_features WHERE timestamp > ?;", (cutoff_utc,))
        conn.execute(
            "DELETE FROM event_stock_links WHERE event_id IN (SELECT id FROM events_log WHERE published_at > ?);",
            (cutoff_utc,),
        )
        conn.execute("DELETE FROM events_log WHERE published_at > ?;", (cutoff_utc,))
        conn.execute("DROP TABLE IF EXISTS sandbox_trades;")
        conn.execute(
            """
            CREATE TABLE sandbox_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                prob REAL NOT NULL,
                entry_price REAL NOT NULL,
                exit_date TEXT,
                exit_price REAL,
                exit_reason TEXT,
                net_pnl_pct REAL,
                net_pnl_inr REAL
            );
            """
        )


def run_sandbox() -> None:
    print("1. Initializing isolated sandbox.db frozen at 2026-12-02 15:30 IST...")
    init_sandbox_db()

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_cols = bundle["features"]

    # Load Dec 3-9 staging feeds from read-only main DB
    start_utc = _ist_to_utc_iso("2026-12-02", "15:30")
    with sqlite3.connect(DEFAULT_DB_PATH) as src:
        src.row_factory = sqlite3.Row
        sim_dates = [
            r["date"]
            for r in src.execute(
                "SELECT DISTINCT date FROM market_daily WHERE date >= '2026-12-03' AND date <= '2026-12-09' ORDER BY date;"
            ).fetchall()
        ]
        staged_events = [
            tuple(r)
            for r in src.execute(
                "SELECT id, published_at, ingested_at, pillar, source, headline, summary, url, url_hash, tickers_mentioned, raw_tags FROM events_log WHERE published_at > ? ORDER BY published_at;",
                (start_utc,),
            ).fetchall()
        ]
        staged_links = [
            tuple(r)
            for r in src.execute(
                "SELECT l.event_id, l.ticker, l.link_type, l.impact_weight, l.polarity, l.surprise_score, l.effective_trade_date FROM event_stock_links l JOIN events_log e ON e.id = l.event_id WHERE e.published_at > ?;",
                (start_utc,),
            ).fetchall()
        ]
        staged_15m = pd.read_sql_query(
            "SELECT * FROM intraday_15m WHERE timestamp > ? ORDER BY timestamp, ticker;",
            src,
            params=(start_utc,),
        )
        staged_daily = pd.read_sql_query(
            "SELECT * FROM market_daily WHERE date >= '2026-12-03' AND date <= '2026-12-09';",
            src,
        )
        staged_macro = pd.read_sql_query(
            "SELECT * FROM macro_daily WHERE date >= '2026-12-03' AND date <= '2026-12-09';",
            src,
        )
        staged_dfeat = pd.read_sql_query(
            "SELECT * FROM daily_features WHERE date >= '2026-12-03' AND date <= '2026-12-09';",
            src,
        )

    links_by_event: dict[int, list[tuple]] = {}
    for lnk in staged_links:
        links_by_event.setdefault(lnk[0], []).append(lnk)

    ev_idx = 0
    open_positions: list[dict] = []
    closed_trades: list[dict] = []

    print(f"2. Starting 15-min chronological replay across {len(sim_dates)} trading days: {sim_dates}\n")

    with sqlite3.connect(SANDBOX_DB) as sb:
        sb.row_factory = sqlite3.Row
        prev_date = "2026-12-02"

        for sim_date in sim_dates:
            pre_cutoff_utc = _ist_to_utc_iso(sim_date, "08:45")
            eod_cutoff_utc = _ist_to_utc_iso(sim_date, "15:30")

            # --- 08:45 IST: Ingest overnight + pre-market news ---
            pre_events = []
            pre_links = []
            while ev_idx < len(staged_events) and staged_events[ev_idx][1] <= pre_cutoff_utc:
                ev = staged_events[ev_idx]
                pre_events.append(ev)
                pre_links.extend(links_by_event.get(ev[0], []))
                ev_idx += 1

            if pre_events:
                sb.executemany(
                    "INSERT OR IGNORE INTO events_log (id, published_at, ingested_at, pillar, source, headline, summary, url, url_hash, tickers_mentioned, raw_tags) VALUES (?,?,?,?,?,?,?,?,?,?,?);",
                    pre_events,
                )
            if pre_links:
                sb.executemany(
                    "INSERT OR IGNORE INTO event_stock_links (event_id, ticker, link_type, impact_weight, polarity, surprise_score, effective_trade_date) VALUES (?,?,?,?,?,?,?);",
                    pre_links,
                )

            # Score using prev_date features + overnight news
            feat_df = pd.read_sql_query(
                "SELECT * FROM daily_features WHERE date = ?;",
                sb,
                params=(prev_date,),
            )
            ov_news = pd.read_sql_query(
                """
                SELECT ticker, SUM(polarity * impact_weight * surprise_score) AS ov_score
                FROM event_stock_links l
                JOIN events_log e ON e.id = l.event_id
                WHERE e.published_at > ? AND e.published_at <= ?
                GROUP BY ticker;
                """,
                sb,
                params=(_ist_to_utc_iso(prev_date, "15:30"), pre_cutoff_utc),
            )
            feat_df = feat_df.merge(ov_news, on="ticker", how="left")
            feat_df["ov_score"] = feat_df["ov_score"].fillna(0.0)
            feat_df["news_score_1d"] = feat_df["ov_score"]
            feat_df["news_score_3d"] = feat_df["news_score_3d"] + feat_df["ov_score"]
            feat_df["rvol_20d"] = feat_df["rvol_20d"].clip(0.0, 10.0)

            valid = feat_df.dropna(subset=feature_cols).copy()
            probs = model.predict_proba(valid[feature_cols])
            valid["p_fall"] = probs[:, 0]
            valid["p_rise"] = probs[:, 2]

            # Candidate signals: top 3 Longs (non-portfolio, P(Rise)>=0.45) + top 2 Portfolio Shorts (P(Fall)>=0.45)
            long_cands = valid[(valid["in_portfolio"] == 0) & (valid["p_rise"] >= 0.45)].sort_values("p_rise", ascending=False).head(3)
            short_cands = valid[(valid["in_portfolio"] == 1) & (valid["p_fall"] >= 0.45)].sort_values("p_fall", ascending=False).head(2)

            print(f"[{sim_date} 08:45 IST] Pre-mkt news ingested: {len(pre_events)} | Long signals: {len(long_cands)} | Portfolio Short signals: {len(short_cands)}")

            # --- 09:15 -> 15:30 IST: Stream 15-minute bars & intraday news ---
            day_15m = staged_15m[(staged_15m["timestamp"] >= _ist_to_utc_iso(sim_date, "09:15")) & (staged_15m["timestamp"] <= eod_cutoff_utc)]
            slots = sorted(day_15m["timestamp"].unique())

            if slots:
                first_slot_bars = day_15m[day_15m["timestamp"] == slots[0]].set_index("ticker")
                held_tickers = {p["ticker"] for p in open_positions}

                for _, cr in long_cands.iterrows():
                    t = cr["ticker"]
                    if t not in held_tickers and t in first_slot_bars.index:
                        ep = float(first_slot_bars.loc[t, "open"])
                        open_positions.append({"entry_date": sim_date, "ticker": t, "side": "LONG", "prob": round(float(cr["p_rise"]), 3), "entry_price": ep, "days_held": 0})
                        held_tickers.add(t)
                        print(f"  [09:15 IST] OPEN LONG  {t:10s} @ ₹{ep:.2f} (P(Rise)={cr['p_rise']:.1%})")

                for _, cr in short_cands.iterrows():
                    t = cr["ticker"]
                    if t not in held_tickers and t in first_slot_bars.index:
                        ep = float(first_slot_bars.loc[t, "open"])
                        open_positions.append({"entry_date": sim_date, "ticker": t, "side": "SHORT", "prob": round(float(cr["p_fall"]), 3), "entry_price": ep, "days_held": 0})
                        held_tickers.add(t)
                        print(f"  [09:15 IST] OPEN SHORT {t:10s} @ ₹{ep:.2f} (P(Fall)={cr['p_fall']:.1%})")

            intraday_news_cnt = 0
            for ts in slots:
                # Stream news arriving up to this 15m slot
                slot_events, slot_links = [], []
                while ev_idx < len(staged_events) and staged_events[ev_idx][1] <= ts:
                    ev = staged_events[ev_idx]
                    slot_events.append(ev)
                    slot_links.extend(links_by_event.get(ev[0], []))
                    ev_idx += 1
                if slot_events:
                    intraday_news_cnt += len(slot_events)
                    sb.executemany(
                        "INSERT OR IGNORE INTO events_log (id, published_at, ingested_at, pillar, source, headline, summary, url, url_hash, tickers_mentioned, raw_tags) VALUES (?,?,?,?,?,?,?,?,?,?,?);",
                        slot_events,
                    )
                if slot_links:
                    sb.executemany(
                        "INSERT OR IGNORE INTO event_stock_links (event_id, ticker, link_type, impact_weight, polarity, surprise_score, effective_trade_date) VALUES (?,?,?,?,?,?,?);",
                        slot_links,
                    )

                # Stream 15m price bars for this slot into sandbox.db
                slot_bars = day_15m[day_15m["timestamp"] == ts]
                sb.executemany(
                    "INSERT OR REPLACE INTO intraday_15m (timestamp, ticker, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?);",
                    [tuple(x) for x in slot_bars[["timestamp", "ticker", "open", "high", "low", "close", "volume"]].itertuples(index=False, name=None)],
                )

                # Check SL (-2%) / TP (+5%) intrabar on open positions
                bar_map = slot_bars.set_index("ticker")
                still_open = []
                ist_hhmm = pd.to_datetime(ts, utc=True).tz_convert("Asia/Kolkata").strftime("%H:%M")
                for pos in open_positions:
                    t = pos["ticker"]
                    if t not in bar_map.index:
                        still_open.append(pos)
                        continue
                    px = float(bar_map.loc[t, "close"])
                    raw_ret = ((px / pos["entry_price"]) - 1.0) * 100.0
                    if pos["side"] == "SHORT":
                        raw_ret = -raw_ret

                    if raw_ret <= STOP_LOSS_PCT or raw_ret >= TAKE_PROFIT_PCT:
                        reason = "TP +5%" if raw_ret >= TAKE_PROFIT_PCT else "SL -2%"
                        net_pct = raw_ret - SLIPPAGE_PCT
                        net_inr = POSITION_NOTIONAL_INR * (net_pct / 100.0)
                        closed_trades.append({**pos, "exit_date": sim_date, "exit_price": px, "exit_reason": reason, "net_pnl_pct": round(net_pct, 2), "net_pnl_inr": round(net_inr, 2)})
                        print(f"  [{ist_hhmm} IST] CLOSE {pos['side']:5s} {t:10s} @ ₹{px:.2f} ({reason}) -> Net {net_pct:+.2f}% (₹{net_inr:+.2f})")
                    else:
                        still_open.append(pos)
                open_positions = still_open

            # --- 15:35 IST: Append EOD daily & macro rows ---
            d_mkt = staged_daily[staged_daily["date"] == sim_date]
            d_mac = staged_macro[staged_macro["date"] == sim_date]
            d_feat = staged_dfeat[staged_dfeat["date"] == sim_date]
            if not d_mkt.empty:
                sb.executemany(
                    "INSERT OR REPLACE INTO market_daily (date, ticker, open, high, low, close, adj_close, volume, delivery_qty, delivery_pct) VALUES (?,?,?,?,?,?,?,?,?,?);",
                    [tuple(None if pd.isna(v) else v for v in r) for r in d_mkt.itertuples(index=False, name=None)],
                )
            if not d_mac.empty:
                sb.executemany(
                    "INSERT OR REPLACE INTO macro_daily (date, symbol, name, close, pct_change) VALUES (?,?,?,?,?);",
                    [tuple(None if pd.isna(v) else v for v in r) for r in d_mac.itertuples(index=False, name=None)],
                )
            if not d_feat.empty:
                cols = list(d_feat.columns)
                placeholders = ",".join(["?"] * len(cols))
                sb.executemany(
                    f"INSERT OR REPLACE INTO daily_features ({','.join(cols)}) VALUES ({placeholders});",
                    [tuple(None if pd.isna(v) else v for v in r) for r in d_feat.itertuples(index=False, name=None)],
                )

            # Increment holding days & mark-to-market summary
            for pos in open_positions:
                pos["days_held"] += 1

            print(f"[{sim_date} 15:35 IST] Intraday 15m slots={len(slots)}, intraday news={intraday_news_cnt}, open_pos={len(open_positions)}, closed_trades={len(closed_trades)}\n")
            prev_date = sim_date

        # Final EOD mark-to-market on Dec 9 close for any remaining open positions
        dec9_cls = staged_daily[staged_daily["date"] == sim_dates[-1]].set_index("ticker")
        for pos in open_positions:
            t = pos["ticker"]
            px = float(dec9_cls.loc[t, "close"]) if t in dec9_cls.index else pos["entry_price"]
            raw_ret = ((px / pos["entry_price"]) - 1.0) * 100.0
            if pos["side"] == "SHORT":
                raw_ret = -raw_ret
            net_pct = raw_ret - SLIPPAGE_PCT
            net_inr = POSITION_NOTIONAL_INR * (net_pct / 100.0)
            closed_trades.append({**pos, "exit_date": sim_dates[-1], "exit_price": px, "exit_reason": "EOD_MTM", "net_pnl_pct": round(net_pct, 2), "net_pnl_inr": round(net_inr, 2)})

        if closed_trades:
            sb.executemany(
                """
                INSERT INTO sandbox_trades (entry_date, ticker, side, prob, entry_price, exit_date, exit_price, exit_reason, net_pnl_pct, net_pnl_inr)
                VALUES (:entry_date, :ticker, :side, :prob, :entry_price, :exit_date, :exit_price, :exit_reason, :net_pnl_pct, :net_pnl_inr);
                """,
                closed_trades,
            )

    # Save CSV summary & print scorecard
    trades_df = pd.DataFrame(closed_trades)
    csv_path = SANDBOX_DIR / "sandbox_trades.csv"
    trades_df.to_csv(csv_path, index=False)

    print("=== SANDBOX REPLAY SCORECARD (Dec 3 -> Dec 9, ₹10,000/trade, 0.15% slippage) ===")
    if trades_df.empty:
        print("No trades triggered.")
    else:
        wins = int((trades_df["net_pnl_pct"] > 0).sum())
        total = len(trades_df)
        tot_inr = float(trades_df["net_pnl_inr"].sum())
        print(f"Total Trades: {total} | Win Rate: {wins}/{total} ({wins/total*100:.1f}%) | Net PnL: ₹{tot_inr:+.2f}")
        print(trades_df[["entry_date", "ticker", "side", "prob", "entry_price", "exit_date", "exit_price", "exit_reason", "net_pnl_pct", "net_pnl_inr"]].to_string(index=False))
    print(f"\nSandbox DB: {SANDBOX_DB}")
    print(f"Trades CSV: {csv_path}")


if __name__ == "__main__":
    run_sandbox()
