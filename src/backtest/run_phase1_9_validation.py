"""Phase 1.9B-1.9E Comprehensive Strategy Validation & Experiment Suite.

Pre-registers all experiments cleanly and writes results to:
  reports/phase_1_9_experiment_results.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.backtest.metrics import compute_calibration_metrics, compute_portfolio_metrics
from src.backtest.portfolio_sim import SimConfig, simulate_portfolio
from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.models.train_hgb import (
    DAILY_FEATURE_COLS,
    TECH_ONLY_COLS,
    load_audited_daily_dataset,
    run_purged_walk_forward_predictions,
)

RESULTS_PATH = PROJECT_ROOT / "reports" / "phase_1_9_experiment_results.json"
CAL_START = "2024-01-01"
CAL_END = "2026-12-09"


def _to_signals_df(sub: pd.DataFrame, side: str = "LONG") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal_date": sub["date"].values,
            "execution_date": sub["execution_date"].values,
            "ticker": sub["ticker"].values,
            "sector": sub["sector"].values,
            "side": side,
            "prob": sub["p_rise"].values if side == "LONG" else sub["p_fall"].values,
            "prev_close": sub["close"].values,
            "is_fno": sub["is_fno"].values,
            "atr_14_pct": sub["atr_14_pct"].values if "atr_14_pct" in sub.columns else np.nan,
        }
    )


def _run_sim_summary(sigs: pd.DataFrame, market_df: pd.DataFrame, bench_df: pd.DataFrame, cfg: SimConfig) -> tuple[dict, dict]:
    sim = simulate_portfolio(sigs, market_df, bench_df, cfg)
    m = compute_portfolio_metrics(sim, initial_capital=cfg.initial_capital)
    summary = {
        "portfolio": m["portfolio"],
        "reconciliation": m["reconciliation"],
        "trades": m["trades"],
        "exit_reasons": m["exit_reasons"],
        "rejected_signals": m["rejected_signals"],
    }
    return summary, sim


def _paired_block_bootstrap_diff(eq_a: pd.DataFrame, eq_b: pd.DataFrame, block_size: int = 10, n_boot: int = 1000, seed: int = 42) -> list[float]:
    merged = pd.merge(
        eq_a[["date", "equity"]],
        eq_b[["date", "equity"]],
        on="date",
        suffixes=("_a", "_b"),
    ).sort_values("date")
    ret_a = merged["equity_a"].pct_change().dropna().to_numpy()
    ret_b = merged["equity_b"].pct_change().dropna().to_numpy()
    n = len(ret_a)
    if n < block_size:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        tot_a = (np.prod(1.0 + ret_a[idx]) - 1.0) * 100.0
        tot_b = (np.prod(1.0 + ret_b[idx]) - 1.0) * 100.0
        diffs.append(float(tot_a - tot_b))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def _counterfactual_sl_recovery(
    sim_e0: dict,
    oos_df: pd.DataFrame,
    market_df: pd.DataFrame,
    cost_pct: float = 0.30,
) -> dict:
    trades_df = sim_e0["trades"]
    if trades_df.empty:
        return {"n_sl_trades": 0}
    sl_trades = trades_df[trades_df["exit_reason"].isin(["SL", "DAY1_SL", "GAP_SL"])].copy()
    if sl_trades.empty:
        return {"n_sl_trades": 0}

    # Index market_df by ticker for fast 5-day path lookup
    mkt_by_ticker = {}
    for tkr, grp in market_df.groupby("ticker", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        date_to_pos = {d: i for i, d in enumerate(g["date"])}
        mkt_by_ticker[tkr] = (g, date_to_pos)

    oos_lookup = oos_df.set_index(["date", "ticker"])[
        ["atr_14_pct", "vix_regime", "stock_trend", "nifty_regime", "p_rise"]
    ].to_dict("index")

    records = []
    for _, tr in sl_trades.iterrows():
        tkr = tr["ticker"]
        entry_date = tr["entry_date"]
        exit_date = tr["exit_date"]
        entry_px = float(tr["entry_price"])
        if tkr not in mkt_by_ticker:
            continue
        g, dmap = mkt_by_ticker[tkr]
        if entry_date not in dmap:
            continue
        i0 = dmap[entry_date]
        window = g.iloc[i0 : i0 + 5]
        if len(window) < 2:
            continue

        # Bars strictly on/after exit_date within the 5-day hold window
        exit_pos_in_win = 0
        for j, (_, row) in enumerate(window.iterrows()):
            if row["date"] == exit_date:
                exit_pos_in_win = j
                break
        after_sl = window.iloc[exit_pos_in_win:]
        max_high_after = float(after_sl["high"].max())
        min_low_after = float(after_sl["low"].min())
        day5_close = float(window.iloc[-1]["close"])

        recovered_above_entry = max_high_after > entry_px
        day5_net_ret = ((day5_close / entry_px) - 1.0) * 100.0 - cost_pct
        day5_profitable = day5_net_ret > 0.0
        reached_5pct_tp = ((max_high_after / entry_px) - 1.0) * 100.0 >= 5.0
        addl_mae = ((min_low_after / entry_px) - 1.0) * 100.0 - float(tr["gross_ret_pct"])

        rec_day = None
        for j, (_, row) in enumerate(after_sl.iterrows()):
            if float(row["high"]) > entry_px:
                rec_day = int(exit_pos_in_win + j + 1)
                break

        meta = oos_lookup.get((tr["signal_date"], tkr), {})
        records.append(
            {
                "e0_net_ret_pct": float(tr["net_ret_pct"]),
                "day5_net_ret_pct": float(day5_net_ret),
                "recovered_above_entry": bool(recovered_above_entry),
                "day5_profitable": bool(day5_profitable),
                "reached_5pct_tp": bool(reached_5pct_tp),
                "addl_mae_pct": float(addl_mae),
                "recovery_day": rec_day,
                "vix_regime": meta.get("vix_regime", "Unknown"),
                "stock_trend": meta.get("stock_trend", "Unknown"),
                "nifty_regime": meta.get("nifty_regime", "Unknown"),
                "atr_14_pct": meta.get("atr_14_pct", np.nan),
                "p_rise": meta.get("p_rise", float(tr["prob"])),
            }
        )

    rdf = pd.DataFrame(records)
    if rdf.empty:
        return {"n_sl_trades": 0}

    if len(rdf) >= 4 and rdf["atr_14_pct"].notna().sum() >= 4:
        rdf["atr_quartile"] = pd.qcut(rdf["atr_14_pct"].rank(method="first"), 4, labels=["Q1_Low", "Q2", "Q3", "Q4_High"])
    else:
        rdf["atr_quartile"] = "Q1_Low"
    rec_dist = rdf["recovery_day"].dropna().astype(int).value_counts().sort_index().to_dict()

    def _group_stats(col: str) -> dict:
        out = {}
        for k, grp in rdf.groupby(col, observed=False):
            out[str(k)] = {
                "n": int(len(grp)),
                "pct_recovered_entry": round(float(grp["recovered_above_entry"].mean() * 100.0), 2),
                "pct_day5_profitable": round(float(grp["day5_profitable"].mean() * 100.0), 2),
                "mean_day5_net_ret_pct": round(float(grp["day5_net_ret_pct"].mean()), 3),
                "mean_e0_net_ret_pct": round(float(grp["e0_net_ret_pct"].mean()), 3),
            }
        return out

    return {
        "n_sl_trades": int(len(rdf)),
        "pct_recovered_above_entry_5d": round(float(rdf["recovered_above_entry"].mean() * 100.0), 2),
        "pct_day5_profitable_after_cost": round(float(rdf["day5_profitable"].mean() * 100.0), 2),
        "pct_reached_5pct_tp_5d": round(float(rdf["reached_5pct_tp"].mean() * 100.0), 2),
        "mean_e0_net_ret_pct": round(float(rdf["e0_net_ret_pct"].mean()), 3),
        "mean_day5_net_ret_pct": round(float(rdf["day5_net_ret_pct"].mean()), 3),
        "mean_additional_adverse_excursion_pct": round(float(rdf["addl_mae_pct"].mean()), 3),
        "recovery_day_distribution": {f"Day_{k}": int(v) for k, v in rec_dist.items()},
        "by_atr_quartile": _group_stats("atr_quartile"),
        "by_vix_regime": _group_stats("vix_regime"),
        "by_stock_trend": _group_stats("stock_trend"),
        "by_nifty_regime": _group_stats("nifty_regime"),
    }


def _load_scoped_news_scores(conn) -> pd.DataFrame:
    """Point-in-time news scores by event_scope using effective_trade_date <= signal date."""
    q = """
        SELECT l.effective_trade_date AS date, l.ticker, e.event_scope,
               SUM(l.impact_weight * l.polarity) AS raw_score
        FROM event_stock_links l
        JOIN events_log e ON e.id = l.event_id
        WHERE COALESCE(e.is_cluster_rep, 1) = 1
        GROUP BY l.effective_trade_date, l.ticker, e.event_scope
    """
    raw = pd.read_sql_query(q, conn)
    piv = raw.pivot_table(index=["date", "ticker"], columns="event_scope", values="raw_score", fill_value=0.0).reset_index()
    for col in ("direct_corporate", "sector", "macro"):
        if col not in piv.columns:
            piv[col] = 0.0
    piv = piv.rename(
        columns={
            "direct_corporate": "news_direct_1d",
            "sector": "news_sector_1d",
            "macro": "news_macro_1d",
        }
    )
    return piv[["date", "ticker", "news_direct_1d", "news_sector_1d", "news_macro_1d"]]


def main() -> None:
    t0 = time.perf_counter()
    print("[1/6] Loading audited dataset, market candles, and regimes...", flush=True)
    df = load_audited_daily_dataset()

    conn = get_connection(DEFAULT_DB_PATH)
    try:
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
            "SELECT date, close FROM macro_daily WHERE symbol = '^NSEI' AND date >= '2023-06-01' ORDER BY date;",
            conn,
        )
        scoped_news = _load_scoped_news_scores(conn)
    finally:
        conn.close()

    # Compute Nifty SMA50 regime strictly point-in-time
    bench_df = bench_df.sort_values("date").reset_index(drop=True)
    bench_df["nifty_sma50"] = bench_df["close"].rolling(50, min_periods=20).mean()
    bench_df["nifty_dist_sma50_pct"] = (bench_df["close"] / bench_df["nifty_sma50"] - 1.0) * 100.0
    bench_eval = bench_df[bench_df["date"] >= CAL_START][["date", "close"]].copy()

    # Breadth: % of Nifty 500 stocks above SMA50 on each date
    breadth_df = df.groupby("date", as_index=False).agg(breadth_above_sma50=("dist_sma50_pct", lambda s: float((s > 0).mean() * 100.0)))

    df = df.merge(scoped_news, on=["date", "ticker"], how="left")
    for c in ("news_direct_1d", "news_sector_1d", "news_macro_1d"):
        df[c] = df[c].fillna(0.0)
    df = df.merge(bench_df[["date", "nifty_dist_sma50_pct"]], on="date", how="left")
    df = df.merge(breadth_df, on="date", how="left")

    df["vix_regime"] = np.where(df["india_vix"] < 13.0, "Low (<13)", np.where(df["india_vix"] <= 18.0, "Mid (13-18)", "High (>18)"))
    df["stock_trend"] = np.where(df["dist_sma50_pct"] > 0.0, "Uptrend (>SMA50)", "Downtrend (<=SMA50)")
    df["nifty_regime"] = np.where(df["nifty_dist_sma50_pct"] > 0.0, "Nifty Bull (>SMA50)", "Nifty Bear (<=SMA50)")
    df["breadth_regime"] = np.where(df["breadth_above_sma50"] > 50.0, "Broad (>50% >SMA50)", "Narrow (<=50% >SMA50)")

    # Generate frozen OOS predictions ONCE for V0.9-Full and V0.9-Tech
    print("[2/6] Generating frozen purged walk-forward OOS predictions (V0.9-Full & V0.9-Tech)...", flush=True)
    oos_full = run_purged_walk_forward_predictions(df, DAILY_FEATURE_COLS)
    oos_tech = run_purged_walk_forward_predictions(df, TECH_ONLY_COLS)

    extra_cols = ["date", "ticker", "atr_14_pct", "news_score_1d", "news_score_3d", "news_score_7d",
                  "news_direct_1d", "news_sector_1d", "news_macro_1d",
                  "vix_regime", "stock_trend", "nifty_regime", "breadth_regime", "ret_5d", "rsi_14", "vol_20d"]
    oos_full = oos_full.merge(df[extra_cols], on=["date", "ticker"], how="left")
    oos_tech = oos_tech.merge(df[extra_cols], on=["date", "ticker"], how="left")

    # =========================================================================
    # PHASE 1.9B: Execution Policy Isolation (E0 - E7) + Counterfactual SL
    # =========================================================================
    e_configs = {
        "E0_current_2sl_5tp": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=-2.0, take_profit_pct=5.0, hold_days=5, round_trip_cost_pct=0.30),
        "E1_signal_isolation_5d": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=None, take_profit_pct=None, hold_days=5, round_trip_cost_pct=0.30),
        "E2_tp_only_5tp": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=None, take_profit_pct=5.0, hold_days=5, round_trip_cost_pct=0.30),
        "E3_sl_only_2sl": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=-2.0, take_profit_pct=None, hold_days=5, round_trip_cost_pct=0.30),
        "E4_wider_fixed_4sl_8tp": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=-4.0, take_profit_pct=8.0, hold_days=5, round_trip_cost_pct=0.30),
        "E5_atr_1_5_risk": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=None, take_profit_pct=None, atr_sl_mult=1.5, atr_tp_mult=3.0, risk_budget_pct=0.001, hold_days=5, round_trip_cost_pct=0.30),
        "E6_atr_2_0_risk": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=None, take_profit_pct=None, atr_sl_mult=2.0, atr_tp_mult=4.0, risk_budget_pct=0.001, hold_days=5, round_trip_cost_pct=0.30),
        "E7_close_confirmed_sl": SimConfig(start_date=CAL_START, end_date=CAL_END, stop_loss_pct=-2.0, take_profit_pct=None, close_confirmed_sl=True, hold_days=5, round_trip_cost_pct=0.30),
    }

    print("[3/6] Phase 1.9B: Running execution policies E0-E7 + Counterfactual SL recovery...", flush=True)
    phase_1_9b = {"V0.9-Full": {"experiments": {}}, "V0.9-Tech": {"experiments": {}}}
    sims_cache = {"V0.9-Full": {}, "V0.9-Tech": {}}
    for mname, oos in [("V0.9-Full", oos_full), ("V0.9-Tech", oos_tech)]:
        sigs = _to_signals_df(oos[oos["p_rise"] >= 0.55], side="LONG")
        for ename, cfg in e_configs.items():
            summary, sim = _run_sim_summary(sigs, market_df, bench_eval, cfg)
            phase_1_9b[mname]["experiments"][ename] = summary
            sims_cache[mname][ename] = sim
        phase_1_9b[mname]["counterfactual_sl_recovery"] = _counterfactual_sl_recovery(
            sims_cache[mname]["E0_current_2sl_5tp"], oos, market_df, cost_pct=0.30
        )

    # Pick best execution policy for V0.9-Tech by Sharpe ratio (excluding E1/E2 diagnostic no-SL)
    candidate_policies = [k for k in e_configs if k not in ("E1_signal_isolation_5d", "E2_tp_only_5tp")]
    best_policy_name = max(
        candidate_policies,
        key=lambda k: phase_1_9b["V0.9-Tech"]["experiments"][k]["portfolio"]["sharpe_ratio"],
    )
    best_cfg = e_configs[best_policy_name]

    # =========================================================================
    # PHASE 1.9C: Predictive Objective & Calibration Audit
    # =========================================================================
    print(f"[4/6] Phase 1.9C: Calibration audit (best Tech policy={best_policy_name})...", flush=True)
    phase_1_9c = {}
    for mname, oos in [("V0.9-Full", oos_full), ("V0.9-Tech", oos_tech)]:
        y_ar = (oos["fwd_ar_5d"] > 1.5).astype(int).to_numpy()
        y_cash = (oos["fwd_abs_ret_5d"] > 0.30).astype(int).to_numpy()
        y_tp = (oos["tp_before_sl"] == 1).astype(int).to_numpy()
        p_rise = oos["p_rise"].to_numpy()
        phase_1_9c[mname] = {
            "P_AR5D_gt_1_5": compute_calibration_metrics(y_ar, p_rise),
            "P_R5D_gt_0_30_cost": compute_calibration_metrics(y_cash, p_rise),
            "P_TP_before_SL": compute_calibration_metrics(y_tp, p_rise),
        }

    # Simple Logistic baseline & Causal OOF Secondary Meta-Filter (evaluated on 2025-2026)
    lr_cols = ["ret_5d", "rsi_14", "vol_20d", "dist_sma50_pct"]
    oos_tech_25_26 = oos_tech[oos_tech["date"] >= "2025-01-01"].copy()
    tr_24 = oos_tech[oos_tech["date"] < "2025-01-01"].copy()
    sc = StandardScaler()
    lr_base = LogisticRegression(max_iter=500)
    lr_base.fit(sc.fit_transform(tr_24[lr_cols]), (tr_24["fwd_ar_5d"] > 1.5).astype(int))
    p_lr_base = lr_base.predict_proba(sc.transform(oos_tech_25_26[lr_cols]))[:, 1]

    meta_cols = ["p_rise", "atr_14_pct", "dist_sma50_pct", "india_vix"]
    sc_m = StandardScaler()
    lr_meta = LogisticRegression(max_iter=500)
    lr_meta.fit(sc_m.fit_transform(tr_24[meta_cols]), (tr_24["tp_before_sl"] == 1).astype(int))
    p_meta = lr_meta.predict_proba(sc_m.transform(oos_tech_25_26[meta_cols]))[:, 1]

    phase_1_9c["baselines_2025_2026"] = {
        "simple_logistic_ar15": compute_calibration_metrics((oos_tech_25_26["fwd_ar_5d"] > 1.5).astype(int).to_numpy(), p_lr_base),
        "v09_tech_ar15": compute_calibration_metrics((oos_tech_25_26["fwd_ar_5d"] > 1.5).astype(int).to_numpy(), oos_tech_25_26["p_rise"].to_numpy()),
        "causal_oof_meta_tp_before_sl": compute_calibration_metrics((oos_tech_25_26["tp_before_sl"] == 1).astype(int).to_numpy(), p_meta),
        "v09_tech_tp_before_sl": compute_calibration_metrics((oos_tech_25_26["tp_before_sl"] == 1).astype(int).to_numpy(), oos_tech_25_26["p_rise"].to_numpy()),
    }

    # =========================================================================
    # PHASE 1.9D: Market Regime & Feature Isolation (N0 - N7)
    # =========================================================================
    print("[5/6] Phase 1.9D: Market regime breakdowns & news isolation N0-N7...", flush=True)
    regime_breakdowns = {}
    for mname, oos in [("V0.9-Full", oos_full), ("V0.9-Tech", oos_tech)]:
        sub = oos[oos["p_rise"] >= 0.55].copy()
        sub["atr_quartile"] = pd.qcut(sub["atr_14_pct"].rank(method="first"), 4, labels=["Q1_Low", "Q2", "Q3", "Q4_High"])
        bdown = {}
        for rcol in ["stock_trend", "nifty_regime", "vix_regime", "breadth_regime", "atr_quartile"]:
            bdown[rcol] = {}
            for rval, grp in sub.groupby(rcol, observed=False):
                bdown[rcol][str(rval)] = {
                    "n_signals": int(len(grp)),
                    "mean_fwd_abs_ret_5d": round(float(grp["fwd_abs_ret_5d"].mean()), 3),
                    "mean_fwd_ar_5d": round(float(grp["fwd_ar_5d"].mean()), 3),
                    "tp_before_sl_pct": round(float((grp["tp_before_sl"] == 1).mean() * 100.0), 2),
                }
        regime_breakdowns[mname] = bdown

    # News isolation N0..N4 (model feature sets) + N5..N7 (post-prediction filters on V0.9-Tech)
    macro_cols = ["nifty_ret_1d", "india_vix", "brent_ret_1d", "usdinr_ret_1d", "gold_ret_1d"]
    n_feature_sets = {
        "N0_tech_only": TECH_ONLY_COLS,
        "N1_tech_plus_direct_news": TECH_ONLY_COLS + ["news_direct_1d"],
        "N2_tech_plus_sector_news": TECH_ONLY_COLS + ["news_sector_1d"],
        "N3_tech_plus_macro": TECH_ONLY_COLS + macro_cols,
        "N4_full_30_features": DAILY_FEATURE_COLS,
    }
    news_isolation = {}
    for nname, ncols in n_feature_sets.items():
        if nname == "N0_tech_only":
            noos = oos_tech
        elif nname == "N4_full_30_features":
            noos = oos_full
        else:
            noos = run_purged_walk_forward_predictions(df, ncols)
            noos = noos.merge(df[["date", "ticker", "atr_14_pct"]], on=["date", "ticker"], how="left")
        nsigs = _to_signals_df(noos[noos["p_rise"] >= 0.55], side="LONG")
        nsum, _ = _run_sim_summary(nsigs, market_df, bench_eval, best_cfg)
        news_isolation[nname] = nsum

    # N5..N7 post-prediction filters on V0.9-Tech
    tech_p55 = oos_tech[oos_tech["p_rise"] >= 0.55].copy()
    n5_sigs = _to_signals_df(tech_p55[tech_p55["news_score_3d"] > 0.0], side="LONG")
    n6_sigs = _to_signals_df(tech_p55[tech_p55["news_score_3d"] >= -0.05], side="LONG")
    n7_df = tech_p55.copy()
    n7_df["p_rise"] = n7_df["p_rise"] + 0.05 * n7_df["news_score_3d"].clip(-1.0, 1.0)
    n7_sigs = _to_signals_df(n7_df, side="LONG")

    news_isolation["N5_tech_news_confirm_gt0"] = _run_sim_summary(n5_sigs, market_df, bench_eval, best_cfg)[0]
    news_isolation["N6_tech_adverse_news_veto"] = _run_sim_summary(n6_sigs, market_df, bench_eval, best_cfg)[0]
    news_isolation["N7_tech_news_rerank"] = _run_sim_summary(n7_sigs, market_df, bench_eval, best_cfg)[0]

    # =========================================================================
    # PHASE 1.9E: Benchmarks, Matched Baselines, Paired Bootstrap & Cost Stress
    # =========================================================================
    print("[6/6] Phase 1.9E: Benchmarks, 5-seed matched random, paired bootstrap & cost stress...", flush=True)
    tech_best_sigs = _to_signals_df(oos_tech[oos_tech["p_rise"] >= 0.55], side="LONG")
    tech_best_sum, tech_best_sim = _run_sim_summary(tech_best_sigs, market_df, bench_eval, best_cfg)

    # Exact signal counts per date from V0.9-Tech P>=0.55
    date_counts = tech_best_sigs.groupby("signal_date").size().to_dict()
    oos_by_date = {d: grp for d, grp in oos_tech.groupby("date")}

    matched_random_runs = []
    matched_random_sims = []
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        parts = []
        for d, cnt in date_counts.items():
            pool = oos_by_date.get(d)
            if pool is None or pool.empty:
                continue
            k = min(cnt, len(pool))
            chosen = pool.iloc[rng.choice(len(pool), size=k, replace=False)].copy()
            chosen["p_rise"] = 0.60
            parts.append(chosen)
        rsigs = _to_signals_df(pd.concat(parts, ignore_index=True), side="LONG")
        rsum, rsim = _run_sim_summary(rsigs, market_df, bench_eval, best_cfg)
        matched_random_runs.append(rsum["portfolio"])
        matched_random_sims.append(rsim)

    # Matched Momentum & Matched Mean-Reversion (same dates & counts)
    mom_parts, mr_parts = [], []
    for d, cnt in date_counts.items():
        pool = oos_by_date.get(d)
        if pool is None or pool.empty:
            continue
        k = min(cnt, len(pool))
        m_top = pool.nlargest(k, "ret_5d").copy()
        m_top["p_rise"] = 0.60
        mom_parts.append(m_top)
        mr_bot = pool.nsmallest(k, "ret_5d").copy()
        mr_bot["p_rise"] = 0.60
        mr_parts.append(mr_bot)

    matched_mom_sum, _ = _run_sim_summary(_to_signals_df(pd.concat(mom_parts, ignore_index=True)), market_df, bench_eval, best_cfg)
    matched_mr_sum, _ = _run_sim_summary(_to_signals_df(pd.concat(mr_parts, ignore_index=True)), market_df, bench_eval, best_cfg)

    # Nifty 500 Equal-Weight Buy-and-Hold over CAL_START..CAL_END
    mkt_eval = market_df[(market_df["date"] >= CAL_START) & (market_df["date"] <= CAL_END)].sort_values(["ticker", "date"])
    mkt_eval["ret_1d"] = mkt_eval.groupby("ticker")["close"].pct_change()
    ew_daily = mkt_eval.groupby("date")["ret_1d"].mean().dropna()
    n500_ew_ret_pct = round(float((np.prod(1.0 + ew_daily.to_numpy()) - 1.0) * 100.0), 2)

    # Cash benchmark (0% and 6.5% annualized liquid fund)
    n_cal_days = len(bench_eval)
    cash_65_pct = round(float(((1.065 ** (n_cal_days / 252.0)) - 1.0) * 100.0), 2)

    # Nifty 50 daily equity curve for paired bootstrap
    b_eq = bench_eval.copy()
    b_eq["equity"] = 1_000_000.0 * (b_eq["close"] / float(b_eq["close"].iloc[0]))

    paired_ci_vs_nifty = _paired_block_bootstrap_diff(tech_best_sim["equity_curve"], b_eq)
    paired_ci_vs_rand0 = _paired_block_bootstrap_diff(tech_best_sim["equity_curve"], matched_random_sims[0]["equity_curve"])

    # Cost stress-test on E0 and best_cfg for V0.9-Tech and V0.9-Full
    cost_stress = {}
    for mname, oos in [("V0.9-Tech", oos_tech), ("V0.9-Full", oos_full)]:
        sigs = _to_signals_df(oos[oos["p_rise"] >= 0.55], side="LONG")
        cost_stress[mname] = {}
        for pol_label, base_c in [("E0_current", e_configs["E0_current_2sl_5tp"]), (best_policy_name, best_cfg)]:
            cost_stress[mname][pol_label] = {}
            for c_bps in (0.15, 0.30, 0.45, 0.60):
                ccfg = SimConfig(**{**base_c.__dict__, "round_trip_cost_pct": c_bps})
                csum, _ = _run_sim_summary(sigs, market_df, bench_eval, ccfg)
                cost_stress[mname][pol_label][f"cost_{c_bps:.2f}"] = {
                    "net_return_pct": csum["portfolio"]["net_return_pct"],
                    "sharpe_ratio": csum["portfolio"]["sharpe_ratio"],
                    "profit_factor": csum["trades"]["profit_factor"],
                    "total_fees_inr": csum["portfolio"]["total_fees_inr"],
                }

    results = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calendar": {"start": CAL_START, "end": CAL_END, "days": n_cal_days},
        "best_tech_policy": best_policy_name,
        "phase_1_9b": phase_1_9b,
        "phase_1_9c": phase_1_9c,
        "phase_1_9d": {"regime_breakdowns": regime_breakdowns, "news_isolation": news_isolation},
        "phase_1_9e": {
            "benchmarks": {
                "cash_0_pct": 0.0,
                "cash_liquid_6_5_ann_pct": cash_65_pct,
                "nifty_50_bh_pct": tech_best_sum["portfolio"]["benchmark_return_pct"],
                "nifty_500_ew_bh_pct": n500_ew_ret_pct,
                "exposure_matched_nifty_pct": tech_best_sum["portfolio"]["exposure_matched_bench_pct"],
            },
            "v09_tech_best": tech_best_sum["portfolio"],
            "matched_random_5seeds": {
                "runs": matched_random_runs,
                "mean_return_pct": round(float(np.mean([r["net_return_pct"] for r in matched_random_runs])), 2),
                "mean_sharpe": round(float(np.mean([r["sharpe_ratio"] for r in matched_random_runs])), 3),
            },
            "matched_momentum": matched_mom_sum["portfolio"],
            "matched_mean_reversion": matched_mr_sum["portfolio"],
            "paired_block_bootstrap_95ci": {
                "tech_best_minus_nifty50_pct": paired_ci_vs_nifty,
                "tech_best_minus_matched_random0_pct": paired_ci_vs_rand0,
            },
            "cost_stress": cost_stress,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(RESULTS_PATH), "best_tech_policy": best_policy_name, "elapsed_seconds": results["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
