"""Sub-Phase 1.7: Controlled Ablations, Benchmarks, Cost Sensitivity & Mandatory Metrics."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import psutil

from src.backtest.metrics import compute_calibration_metrics, compute_portfolio_metrics
from src.backtest.portfolio_sim import SimConfig, simulate_portfolio
from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.models.train_hgb import (
    DAILY_FEATURE_COLS,
    NEWS_ONLY_COLS,
    TECH_ONLY_COLS,
    load_audited_daily_dataset,
    run_purged_walk_forward_predictions,
)

REPORTS_DIR = PROJECT_ROOT / "reports"


def _to_long_signals(oos_df: pd.DataFrame, prob_col: str, thresh: float) -> pd.DataFrame:
    sub = oos_df[oos_df[prob_col] >= thresh].copy()
    return pd.DataFrame(
        {
            "signal_date": sub["date"],
            "execution_date": sub["execution_date"],
            "ticker": sub["ticker"],
            "sector": sub["sector"],
            "side": "LONG",
            "prob": sub[prob_col],
            "prev_close": sub["close"],
            "is_fno": sub["is_fno"],
        }
    )


def _to_short_signals(oos_df: pd.DataFrame, thresh: float) -> pd.DataFrame:
    sub = oos_df[(oos_df["p_fall"] >= thresh) & (oos_df["is_fno"] == 1)].copy()
    return pd.DataFrame(
        {
            "signal_date": sub["date"],
            "execution_date": sub["execution_date"],
            "ticker": sub["ticker"],
            "sector": sub["sector"],
            "side": "SHORT",
            "prob": sub["p_fall"],
            "prev_close": sub["close"],
            "is_fno": sub["is_fno"],
        }
    )


def _regime_breakdown(trades_df: pd.DataFrame, oos_df: pd.DataFrame) -> dict[str, object]:
    if trades_df.empty:
        return {}
    meta = oos_df[["date", "ticker", "india_vix", "dist_sma50_pct"]].drop_duplicates(["date", "ticker"])
    m = trades_df.merge(meta, left_on=["signal_date", "ticker"], right_on=["date", "ticker"], how="left")
    m["vix_regime"] = np.where(
        m["india_vix"] < 15, "VIX_<15_Low", np.where(m["india_vix"] <= 20, "VIX_15_20_Normal", "VIX_>20_High")
    )
    m["trend_regime"] = np.where(m["dist_sma50_pct"] >= 0, "Above_SMA50", "Below_SMA50")

    out = {"by_vix": {}, "by_trend": {}}
    for grp_col, key in [("vix_regime", "by_vix"), ("trend_regime", "by_trend")]:
        for name, g in m.groupby(grp_col):
            out[key][name] = {
                "n": int(len(g)),
                "win_pct": round(float((g["net_ret_pct"] > 0).mean() * 100.0), 1),
                "mean_net_pct": round(float(g["net_ret_pct"].mean()), 3),
                "net_pnl_inr": round(float(g["net_pnl_inr"].sum()), 2),
            }
    return out


def run_all_ablations() -> dict[str, object]:
    t0 = time.perf_counter()
    proc = psutil.Process()

    print("1. Loading audited point-in-time dataset (T+1 Open -> T+5 Close)...")
    df = load_audited_daily_dataset()
    print(f"   Loaded {len(df):,} clean trainable rows ({df['date'].min()} -> {df['date'].max()}).")

    with get_connection() as conn:
        market_df = pd.read_sql_query(
            """
            SELECT m.date, m.ticker, m.open, m.high, m.low, m.close, m.volume
            FROM market_daily m
            LEFT JOIN instrument_lifecycle l ON l.ticker = m.ticker
            WHERE m.date >= '2023-11-01'
              AND m.date >= COALESCE(l.listed_date, '1900-01-01')
              AND m.close > 0
            ORDER BY m.date, m.ticker;
            """,
            conn,
        )
        bench_df = pd.read_sql_query(
            "SELECT date, close FROM macro_daily WHERE symbol = '^NSEI' AND date >= '2024-01-01' ORDER BY date;",
            conn,
        )

    print("2. Running Purged Walk-Forward experiments (2024, 2025, 2026 folds)...")
    oos_full = run_purged_walk_forward_predictions(df, DAILY_FEATURE_COLS)
    oos_tech = run_purged_walk_forward_predictions(df, TECH_ONLY_COLS)
    oos_news = run_purged_walk_forward_predictions(df, NEWS_ONLY_COLS)

    base_cfg = SimConfig(round_trip_cost_pct=0.30, allow_shorts=False)
    short_cfg = SimConfig(round_trip_cost_pct=0.30, allow_shorts=True)

    # Full Audited Long (V1 Candidate, P_Rise >= 0.55)
    sig_full = _to_long_signals(oos_full, "p_rise", 0.55)
    sim_full = simulate_portfolio(sig_full, market_df, bench_df, base_cfg)
    metrics_full = compute_portfolio_metrics(sim_full)
    metrics_full["calibration"] = compute_calibration_metrics(
        (oos_full["fwd_ar_5d"] > 1.5).astype(int).to_numpy(),
        oos_full["p_rise"].to_numpy(),
    )
    metrics_full["abs_return_calibration"] = compute_calibration_metrics(
        (oos_full["fwd_abs_ret_5d"] > 1.5).astype(int).to_numpy(),
        oos_full["p_rise"].to_numpy(),
    )
    metrics_full["regime_breakdown"] = _regime_breakdown(sim_full["trades"], oos_full)
    metrics_full["excursion_summary"] = {
        "all_oos_mean_abs_ret_5d": round(float(oos_full["fwd_abs_ret_5d"].mean()), 3),
        "p55_long_mean_abs_ret_5d": round(float(oos_full.loc[oos_full["p_rise"] >= 0.55, "fwd_abs_ret_5d"].mean()), 3),
        "p55_long_mean_ar_5d": round(float(oos_full.loc[oos_full["p_rise"] >= 0.55, "fwd_ar_5d"].mean()), 3),
        "p55_long_mean_mae_5d": round(float(oos_full.loc[oos_full["p_rise"] >= 0.55, "mae_5d"].mean()), 3),
        "p55_long_mean_mfe_5d": round(float(oos_full.loc[oos_full["p_rise"] >= 0.55, "mfe_5d"].mean()), 3),
        "p55_long_tp_before_sl_pct": round(float((oos_full.loc[oos_full["p_rise"] >= 0.55, "tp_before_sl"] == 1).mean() * 100.0), 1),
        "purged_rows_dropped_per_fold": oos_full.groupby(oos_full["date"].str[:4])["purged_dropped_rows"].first().to_dict(),
    }

    # Tech-Only & News-Only ablations
    sim_tech = simulate_portfolio(_to_long_signals(oos_tech, "p_rise", 0.55), market_df, bench_df, base_cfg)
    metrics_tech = compute_portfolio_metrics(sim_tech)

    # News-only probabilities rarely exceed 0.55 because base rate of >1.5% is ~35%, so also test 0.45
    sim_news_55 = simulate_portfolio(_to_long_signals(oos_news, "p_rise", 0.55), market_df, bench_df, base_cfg)
    sim_news_45 = simulate_portfolio(_to_long_signals(oos_news, "p_rise", 0.45), market_df, bench_df, base_cfg)
    metrics_news = {
        "thresh_0.55": compute_portfolio_metrics(sim_news_55),
        "thresh_0.45": compute_portfolio_metrics(sim_news_45),
    }

    # Independent Short-Only F&O validation
    sim_short = simulate_portfolio(_to_short_signals(oos_full, 0.55), market_df, bench_df, short_cfg)
    metrics_short = compute_portfolio_metrics(sim_short)

    # Non-ML Baselines: Momentum (top 5 by ret_5d) & Random (10/day)
    mom_sub = df[(df["date"] >= "2024-01-01") & (df["date"] <= "2026-12-31")].copy()
    mom_top = mom_sub.sort_values(["date", "ret_5d"], ascending=[True, False]).groupby("date").head(5)
    sig_mom = pd.DataFrame(
        {
            "signal_date": mom_top["date"],
            "execution_date": mom_top["execution_date"],
            "ticker": mom_top["ticker"],
            "sector": mom_top["sector"],
            "side": "LONG",
            "prob": 0.60,
            "prev_close": mom_top["close"],
            "is_fno": mom_top["is_fno"],
        }
    )
    metrics_mom = compute_portfolio_metrics(simulate_portfolio(sig_mom, market_df, bench_df, base_cfg))

    rng = np.random.default_rng(42)
    rand_sub = mom_sub.sample(n=min(len(mom_sub), 3000), random_state=42)
    sig_rand = pd.DataFrame(
        {
            "signal_date": rand_sub["date"],
            "execution_date": rand_sub["execution_date"],
            "ticker": rand_sub["ticker"],
            "sector": rand_sub["sector"],
            "side": "LONG",
            "prob": rng.uniform(0.55, 0.65, size=len(rand_sub)),
            "prev_close": rand_sub["close"],
            "is_fno": rand_sub["is_fno"],
        }
    )
    metrics_rand = compute_portfolio_metrics(simulate_portfolio(sig_rand, market_df, bench_df, base_cfg))

    # Portfolio Exit-Risk Research Evaluation (all 13 portfolio holdings in OOS)
    port_oos = oos_full[oos_full["in_portfolio"] == 1]
    port_exit = port_oos[port_oos["p_fall"] >= 0.45]
    port_hold = port_oos[port_oos["p_fall"] < 0.45]
    portfolio_exit_eval = {
        "exit_flagged_n": int(len(port_exit)),
        "exit_flagged_mean_abs_ret_5d": round(float(port_exit["fwd_abs_ret_5d"].mean()), 3) if len(port_exit) else None,
        "exit_flagged_mean_ar_5d": round(float(port_exit["fwd_ar_5d"].mean()), 3) if len(port_exit) else None,
        "exit_flagged_mean_mae_5d": round(float(port_exit["mae_5d"].mean()), 3) if len(port_exit) else None,
        "hold_n": int(len(port_hold)),
        "hold_mean_abs_ret_5d": round(float(port_hold["fwd_abs_ret_5d"].mean()), 3) if len(port_hold) else None,
    }

    # Transaction-cost sensitivity on Full Audited Long
    cost_sensitivity = {}
    for cost_pct in (0.15, 0.30, 0.45, 0.60):
        c_sim = simulate_portfolio(
            sig_full, market_df, bench_df, SimConfig(round_trip_cost_pct=cost_pct, allow_shorts=False)
        )
        c_m = compute_portfolio_metrics(c_sim)
        cost_sensitivity[f"{cost_pct:.2f}%"] = {
            "net_return_pct": c_m["portfolio"]["net_return_pct"],
            "sharpe": c_m["portfolio"]["sharpe_ratio"],
            "max_dd_pct": c_m["portfolio"]["max_drawdown_pct"],
            "profit_factor": c_m["trades"]["profit_factor"],
            "expectancy_pct": c_m["trades"]["trade_expectancy_pct"],
        }

    elapsed_sec = round(time.perf_counter() - t0, 2)
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    db_mb = round(DEFAULT_DB_PATH.stat().st_size / (1024 * 1024), 2)

    results = {
        "resource_usage": {
            "ablation_runtime_sec": elapsed_sec,
            "peak_rss_mb": rss_mb,
            "sqlite_db_mb": db_mb,
        },
        "full_audited_long_p55": metrics_full,
        "tech_only_long_p55": metrics_tech,
        "news_only_long": metrics_news,
        "short_only_fno_p55": metrics_short,
        "baseline_momentum_top5": metrics_mom,
        "baseline_random": metrics_rand,
        "portfolio_exit_eval": portfolio_exit_eval,
        "cost_sensitivity": cost_sensitivity,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "phase1_ablation_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAblation & mandatory evaluation complete in {elapsed_sec}s -> {out_path}")
    print("Full Audited Long Summary:", json.dumps(metrics_full["portfolio"], indent=2))
    print("Cost Sensitivity:", json.dumps(cost_sensitivity, indent=2))
    return results


if __name__ == "__main__":
    run_all_ablations()
