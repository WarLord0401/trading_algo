"""MVP 1: Historical Event-Study Engine (Zero ML) to measure statistical edge by pillar & link type."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, get_connection


def _summarize_bucket(df: pd.DataFrame, expected_sign: int) -> dict[str, object]:
    """Compute N, mean AR_1d, mean Fwd_AR_5d, directional win rate, and t-stat."""
    n = len(df)
    if n < 5:
        return {
            "n": n,
            "ar_1d_mean": None,
            "fwd_ar_5d_mean": None,
            "win_rate_5d": None,
            "t_stat_5d": None,
        }

    ar1 = df["abnormal_return_1d"].dropna()
    ar5 = df["fwd_ar_5d"].dropna()
    n5 = len(ar5)
    if n5 < 5:
        return {
            "n": n,
            "ar_1d_mean": round(float(ar1.mean()), 3) if len(ar1) else None,
            "fwd_ar_5d_mean": None,
            "win_rate_5d": None,
            "t_stat_5d": None,
        }

    mean_5 = float(ar5.mean())
    std_5 = float(ar5.std(ddof=1))
    t_stat = (mean_5 / (std_5 / math.sqrt(n5))) if std_5 > 0 else 0.0
    if expected_sign >= 0:
        win_rate = float((ar5 > 0).mean() * 100.0)
    else:
        win_rate = float((ar5 < 0).mean() * 100.0)

    return {
        "n": n5,
        "ar_1d_mean": round(float(ar1.mean()), 3) if len(ar1) else None,
        "fwd_ar_5d_mean": round(mean_5, 3),
        "win_rate_5d": round(win_rate, 1),
        "t_stat_5d": round(t_stat, 2),
    }


def run_event_study(db_path: Path = DEFAULT_DB_PATH) -> dict[str, list[dict[str, object]]]:
    """Evaluate 1d and 5d forward abnormal returns across linked events."""
    with get_connection(db_path) as conn:
        # Compute Nifty 50 5-day forward return for each trading date
        nifty_df = pd.read_sql_query(
            "SELECT date, close AS nifty_close FROM macro_daily WHERE symbol = '^NSEI' ORDER BY date;",
            conn,
        )
        nifty_df["nifty_fwd_5d"] = (
            nifty_df["nifty_close"].shift(-5) / nifty_df["nifty_close"] - 1.0
        ) * 100.0

        links_df = pd.read_sql_query(
            """
            SELECT
                l.effective_trade_date AS date,
                l.ticker,
                l.link_type,
                l.impact_weight,
                l.polarity,
                l.surprise_score,
                e.pillar,
                f.abnormal_return_1d,
                f.fwd_ret_5d,
                f.in_portfolio
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            JOIN daily_features f
                ON f.date = l.effective_trade_date AND f.ticker = l.ticker
            WHERE f.fwd_ret_5d IS NOT NULL;
            """,
            conn,
        )

    df = links_df.merge(nifty_df[["date", "nifty_fwd_5d"]], on="date", how="left")
    df["fwd_ar_5d"] = df["fwd_ret_5d"] - df["nifty_fwd_5d"].fillna(0.0)
    df["signal_score"] = df["polarity"] * df["impact_weight"]

    # Collapse multiple same-day events per (date, ticker, link_type, pillar) to avoid double counting
    agg_df = (
        df.groupby(["date", "ticker", "link_type", "pillar", "in_portfolio"], as_index=False)
        .agg(
            signal_score=("signal_score", "sum"),
            abnormal_return_1d=("abnormal_return_1d", "first"),
            fwd_ar_5d=("fwd_ar_5d", "first"),
        )
    )

    by_link_type: list[dict[str, object]] = []
    for link_type in ("direct", "macro_exposure"):
        sub = agg_df[agg_df["link_type"] == link_type]
        for label, sign, mask in [
            ("Bullish (> +0.05)", 1, sub["signal_score"] > 0.05),
            ("Bearish (< -0.05)", -1, sub["signal_score"] < -0.05),
        ]:
            stats = _summarize_bucket(sub[mask], expected_sign=sign)
            by_link_type.append({"link_type": link_type, "direction": label, **stats})

    by_pillar: list[dict[str, object]] = []
    for pillar in sorted(agg_df["pillar"].unique()):
        sub = agg_df[agg_df["pillar"] == pillar]
        for label, sign, mask in [
            ("Bullish", 1, sub["signal_score"] > 0.05),
            ("Bearish", -1, sub["signal_score"] < -0.05),
        ]:
            stats = _summarize_bucket(sub[mask], expected_sign=sign)
            by_pillar.append({"pillar": pillar, "direction": label, **stats})

    portfolio_sub = agg_df[agg_df["in_portfolio"] == 1]
    portfolio_summary: list[dict[str, object]] = []
    for label, sign, mask in [
        ("Bullish", 1, portfolio_sub["signal_score"] > 0.05),
        ("Bearish", -1, portfolio_sub["signal_score"] < -0.05),
    ]:
        stats = _summarize_bucket(portfolio_sub[mask], expected_sign=sign)
        portfolio_summary.append({"scope": "portfolio_holdings", "direction": label, **stats})

    return {
        "by_link_type": by_link_type,
        "by_pillar": by_pillar,
        "portfolio": portfolio_summary,
    }


def print_event_study_report(results: dict[str, list[dict[str, object]]]) -> None:
    print("=== MVP 1: HISTORICAL EVENT-STUDY RESULTS (2022-2026) ===\n")

    print("1. BY LINK TYPE (Direct Company Mention vs. Macro Exposure)")
    print("-" * 85)
    for r in results["by_link_type"]:
        print(
            f"{r['link_type']:15s} | {r['direction']:18s} | N={r['n']:6d} | "
            f"AR1d={str(r['ar_1d_mean']):>7s}% | FwdAR5d={str(r['fwd_ar_5d_mean']):>7s}% | "
            f"Win={str(r['win_rate_5d']):>5s}% | t={str(r['t_stat_5d']):>6s}"
        )

    print("\n2. BY PILLAR & DIRECTION")
    print("-" * 85)
    for r in results["by_pillar"]:
        print(
            f"{r['pillar']:17s} | {r['direction']:8s} | N={r['n']:6d} | "
            f"AR1d={str(r['ar_1d_mean']):>7s}% | FwdAR5d={str(r['fwd_ar_5d_mean']):>7s}% | "
            f"Win={str(r['win_rate_5d']):>5s}% | t={str(r['t_stat_5d']):>6s}"
        )

    print("\n3. YOUR PORTFOLIO HOLDINGS ONLY")
    print("-" * 85)
    for r in results["portfolio"]:
        print(
            f"{r['scope']:18s} | {r['direction']:8s} | N={r['n']:6d} | "
            f"AR1d={str(r['ar_1d_mean']):>7s}% | FwdAR5d={str(r['fwd_ar_5d_mean']):>7s}% | "
            f"Win={str(r['win_rate_5d']):>5s}% | t={str(r['t_stat_5d']):>6s}"
        )


if __name__ == "__main__":
    print_event_study_report(run_event_study())
