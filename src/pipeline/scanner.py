"""Portfolio Short/Exit Risk Scanner and Non-Portfolio Rise-Potential Scanner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.db.database import DEFAULT_DB_PATH, get_connection


def _get_recent_headline(conn, ticker: str, as_of_date: str) -> str:
    row = conn.execute(
        """
        SELECT e.headline, l.link_type
        FROM event_stock_links l
        JOIN events_log e ON e.id = l.event_id
        WHERE l.ticker = ? AND l.effective_trade_date <= ?
        ORDER BY l.effective_trade_date DESC, CASE WHEN l.link_type = 'direct' THEN 0 ELSE 1 END, e.id DESC
        LIMIT 1;
        """,
        (ticker, as_of_date),
    ).fetchone()
    if not row:
        return "-"
    prefix = "[Direct] " if row["link_type"] == "direct" else "[Macro] "
    hl = row["headline"]
    return prefix + (hl[:62] + "..." if len(hl) > 65 else hl)


def run_scan(
    db_path: Path = DEFAULT_DB_PATH,
    top_n_rise: int = 15,
) -> dict[str, object]:
    """Scan latest daily_features for portfolio downside risks and non-portfolio rise candidates."""
    with get_connection(db_path) as conn:
        latest_date_row = conn.execute(
            "SELECT MAX(date) AS d FROM daily_features;"
        ).fetchone()
        latest_date = latest_date_row["d"] if latest_date_row else None
        if not latest_date:
            return {"as_of_date": None, "portfolio": [], "rise_candidates": []}

        df = pd.read_sql_query(
            """
            SELECT
                f.*,
                i.company_name,
                i.sector,
                p.qty,
                p.avg_buy_price
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            LEFT JOIN portfolio_holdings p ON p.ticker = f.ticker
            WHERE f.date = ?;
            """,
            conn,
            params=(latest_date,),
        )

        # Portfolio Short / Exit Risk Score (higher = more bearish / downside pressure)
        port_df = df[df["in_portfolio"] == 1].copy()
        port_df["news_7d"] = port_df["news_score_7d"].fillna(0.0)
        port_df["ar_1d"] = port_df["abnormal_return_1d"].fillna(0.0)
        port_df["r5d"] = port_df["ret_5d"].fillna(0.0)
        port_df["rsi"] = port_df["rsi_14"].fillna(50.0)

        port_df["bear_score"] = (
            (-port_df["news_7d"] * 2.0)
            + (-port_df["ar_1d"] * 0.6)
            + (-port_df["r5d"] * 0.4)
            + ((50.0 - port_df["rsi"]) * 0.08)
        )
        port_df = port_df.sort_values("bear_score", ascending=False)

        portfolio_rows: list[dict[str, object]] = []
        for _, r in port_df.iterrows():
            bear = float(r["bear_score"])
            is_fno = int(r["is_fno"])
            if bear >= 1.5:
                action = "F&O SHORT / HEDGE" if is_fno == 1 else "EXIT/TRIM (CNC) or MIS SHORT"
            elif bear >= 0.3:
                action = "WATCH (WEAK)"
            else:
                action = "HOLD / OK"

            ap = float(r["avg_buy_price"]) if pd.notna(r["avg_buy_price"]) else None
            cls = float(r["close"]) if pd.notna(r["close"]) else None
            pnl_pct = ((cls - ap) / ap * 100.0) if (ap and cls) else None

            portfolio_rows.append(
                {
                    "ticker": r["ticker"],
                    "close": round(cls, 2) if cls is not None else None,
                    "pnl_pct": round(pnl_pct, 2) if pnl_pct is not None else None,
                    "is_fno": is_fno,
                    "bear_score": round(bear, 2),
                    "news_7d": round(float(r["news_7d"]), 2),
                    "ar_1d": round(float(r["ar_1d"]), 2),
                    "ret_5d": round(float(r["r5d"]), 2),
                    "rsi_14": round(float(r["rsi"]), 1),
                    "action": action,
                    "catalyst": _get_recent_headline(conn, r["ticker"], latest_date),
                }
            )

        # Non-Portfolio Rise Potential Score (higher = stronger bullish catalyst + momentum)
        non_df = df[df["in_portfolio"] == 0].copy()
        non_df = non_df[non_df["close"].notna() & (non_df["rvol_20d"].fillna(0.0) >= 0.8)]
        non_df["news_7d"] = non_df["news_score_7d"].fillna(0.0)
        non_df["ar_1d"] = non_df["abnormal_return_1d"].fillna(0.0)
        non_df["r5d"] = non_df["ret_5d"].fillna(0.0)
        non_df["rvol"] = non_df["rvol_20d"].fillna(1.0).clip(0.0, 5.0)
        non_df["rsi"] = non_df["rsi_14"].fillna(50.0)

        # Prefer stocks with positive catalyst + abnormal return + healthy RSI (not >80 overbought)
        non_df["rise_score"] = (
            (non_df["news_7d"] * 2.0)
            + (non_df["ar_1d"] * 0.7)
            + (non_df["r5d"] * 0.35)
            + ((non_df["rvol"] - 1.0) * 1.2)
            - (non_df["rsi"] - 72.0).clip(lower=0.0) * 0.3
        )
        non_df = non_df.sort_values("rise_score", ascending=False).head(top_n_rise)

        rise_rows: list[dict[str, object]] = []
        for _, r in non_df.iterrows():
            rise_rows.append(
                {
                    "ticker": r["ticker"],
                    "sector": r["sector"] or "-",
                    "close": round(float(r["close"]), 2),
                    "rise_score": round(float(r["rise_score"]), 2),
                    "news_7d": round(float(r["news_7d"]), 2),
                    "ar_1d": round(float(r["ar_1d"]), 2),
                    "ret_5d": round(float(r["r5d"]), 2),
                    "rvol_20d": round(float(r["rvol"]), 2),
                    "rsi_14": round(float(r["rsi"]), 1),
                    "catalyst": _get_recent_headline(conn, r["ticker"], latest_date),
                }
            )

    return {
        "as_of_date": latest_date,
        "portfolio": portfolio_rows,
        "rise_candidates": rise_rows,
    }


def print_scan_report(report: dict[str, object]) -> None:
    print(f"=== MARKET INTELLIGENCE SCAN (as of {report['as_of_date']}) ===\n")

    print("1. YOUR PORTFOLIO: SHORT / EXIT RISK SCANNER")
    print("-" * 115)
    for r in report["portfolio"]:
        pnl_s = f"{r['pnl_pct']:+6.2f}%" if r["pnl_pct"] is not None else "    N/A"
        print(
            f"{r['ticker']:10s} | Cls={r['close']:7.2f} ({pnl_s}) | Bear={r['bear_score']:+5.2f} | "
            f"News7d={r['news_7d']:+5.2f} | AR1d={r['ar_1d']:+5.2f}% | 5d={r['ret_5d']:+6.2f}% | "
            f"RSI={r['rsi_14']:4.1f} | {r['action']:28s} | {r['catalyst']}"
        )

    print("\n2. NON-PORTFOLIO NIFTY 500: TOP RISE-POTENTIAL CANDIDATES")
    print("-" * 115)
    for r in report["rise_candidates"]:
        print(
            f"{r['ticker']:12s} | Cls={r['close']:8.2f} | Rise={r['rise_score']:+5.2f} | "
            f"News7d={r['news_7d']:+5.2f} | AR1d={r['ar_1d']:+5.2f}% | 5d={r['ret_5d']:+6.2f}% | "
            f"RVOL={r['rvol_20d']:4.2f} | RSI={r['rsi_14']:4.1f} | {r['catalyst']}"
        )


if __name__ == "__main__":
    print_scan_report(run_scan())
