"""Phase 1.9A / 1.9E: Mandatory Quantitative, Reconciliation, and Matched-Benchmark Metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def compute_portfolio_metrics(
    sim_out: dict[str, object],
    initial_capital: float = 1_000_000.0,
) -> dict[str, object]:
    """Compute reconciled portfolio, exposure, trade, bootstrap, and breakdown metrics."""
    trades: pd.DataFrame = sim_out["trades"]
    eq: pd.DataFrame = sim_out["equity_curve"]
    rejected: pd.DataFrame = sim_out["rejected"]
    total_turnover = float(sim_out.get("total_turnover_inr", 0.0))
    total_fees = float(sim_out.get("total_fees_inr", 0.0))
    recon = sim_out.get("reconciliation", {})

    if eq.empty:
        return {"error": "Empty equity curve"}

    eq = eq.sort_values("date").reset_index(drop=True)
    eq["daily_ret"] = eq["equity"].pct_change().fillna(0.0)

    final_eq = float(eq["equity"].iloc[-1])
    net_ret_pct = ((final_eq / initial_capital) - 1.0) * 100.0

    bench_valid = eq["benchmark_close"].dropna()
    bench_ret_pct = (
        ((float(bench_valid.iloc[-1]) / float(bench_valid.iloc[0])) - 1.0) * 100.0
        if len(bench_valid) >= 2
        else 0.0
    )

    roll_max = eq["equity"].cummax()
    dd = ((eq["equity"] / roll_max) - 1.0) * 100.0
    max_dd_pct = float(dd.min())

    mean_d = float(eq["daily_ret"].mean())
    std_d = float(eq["daily_ret"].std(ddof=1)) if len(eq) > 1 else 0.0
    downside = eq.loc[eq["daily_ret"] < 0, "daily_ret"]
    down_std = float(np.sqrt((downside ** 2).mean())) if len(downside) > 0 else 0.0
    sharpe = (mean_d / std_d) * math.sqrt(252) if std_d > 0 else 0.0
    sortino = (mean_d / down_std) * math.sqrt(252) if down_std > 0 else 0.0

    eq["month"] = eq["date"].str[:7]
    m_start = eq.groupby("month")["equity"].first()
    m_end = eq.groupby("month")["equity"].last()
    m_ret = ((m_end / m_start) - 1.0) * 100.0
    pos_months = int((m_ret > 0).sum())
    tot_months = int(len(m_ret))

    # Block bootstrap 95% CI on daily portfolio returns
    rng = np.random.default_rng(42)
    rets = eq["daily_ret"].to_numpy()
    n_days = len(rets)
    block_len = 5
    boot_totals = []
    if n_days >= block_len:
        n_blocks = max(1, n_days // block_len)
        starts = np.arange(0, n_days - block_len + 1)
        for _ in range(500):
            chosen = rng.choice(starts, size=n_blocks, replace=True)
            sample = np.concatenate([rets[s : s + block_len] for s in chosen])
            boot_totals.append((float(np.prod(1.0 + sample)) - 1.0) * 100.0)
        ci_low, ci_high = np.percentile(boot_totals, [2.5, 97.5])
    else:
        ci_low, ci_high = net_ret_pct, net_ret_pct

    # Separate Intraday vs EOD overnight utilization metrics
    avg_intraday_util = float(eq["intraday_utilization_pct"].mean())
    max_intraday_util = float(eq["intraday_utilization_pct"].max())
    avg_eod_exp = float(eq["eod_exposure_pct"].mean())
    max_eod_exp = float(eq["eod_exposure_pct"].max())
    avg_cash_res = float(eq["reserved_cash_pct"].mean())

    # Exposure-matched Nifty return (invest Nifty only in proportion to avg_intraday_util)
    exp_matched_bench_pct = bench_ret_pct * (avg_intraday_util / 100.0)

    if trades.empty:
        trade_stats = {
            "n_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "trade_expectancy_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "date_clustered_expectancy_pct": 0.0,
            "max_consecutive_losses": 0,
        }
        yearly, sector_top, exit_reasons = {}, {}, {}
    else:
        wins = trades[trades["net_ret_pct"] > 0]
        losses = trades[trades["net_ret_pct"] <= 0]
        sum_win = float(wins["net_pnl_inr"].sum())
        sum_loss = abs(float(losses["net_pnl_inr"].sum()))
        pf = (sum_win / sum_loss) if sum_loss > 0 else float("inf")

        max_consec, cur = 0, 0
        for val in (trades["net_ret_pct"] <= 0).tolist():
            if val:
                cur += 1
                max_consec = max(max_consec, cur)
            else:
                cur = 0

        date_clustered = trades.groupby("entry_date")["net_ret_pct"].mean()

        trade_stats = {
            "n_trades": int(len(trades)),
            "win_rate_pct": round(float(len(wins) / len(trades) * 100.0), 2),
            "profit_factor": round(pf, 3),
            "trade_expectancy_pct": round(float(trades["net_ret_pct"].mean()), 3),
            "avg_win_pct": round(float(wins["net_ret_pct"].mean()), 3) if len(wins) else 0.0,
            "avg_loss_pct": round(float(losses["net_ret_pct"].mean()), 3) if len(losses) else 0.0,
            "date_clustered_expectancy_pct": round(float(date_clustered.mean()), 3),
            "date_clustered_median_pct": round(float(date_clustered.median()), 3),
            "unique_entry_dates": int(trades["entry_date"].nunique()),
            "max_consecutive_losses": max_consec,
            "avg_days_held": round(float(trades["days_held"].mean()), 2),
        }
        # Attribution by exit_date year so sum(yearly_pnl) == realized_pnl_inr exactly
        trades = trades.copy()
        trades["exit_year"] = trades["exit_date"].str[:4]
        yearly = {
            yr: {
                "n": int(len(g)),
                "win_pct": round(float((g["net_ret_pct"] > 0).mean() * 100.0), 1),
                "mean_net_pct": round(float(g["net_ret_pct"].mean()), 3),
                "net_pnl_inr": round(float(g["net_pnl_inr"].sum()), 2),
            }
            for yr, g in trades.groupby("exit_year")
        }
        sec_g = trades.groupby("sector").agg(
            n=("net_ret_pct", "count"),
            win_pct=("net_ret_pct", lambda s: round(float((s > 0).mean() * 100.0), 1)),
            net_pnl_inr=("net_pnl_inr", "sum"),
        ).sort_values("n", ascending=False)
        sector_top = {
            sec: {
                "n": int(r["n"]),
                "win_pct": float(r["win_pct"]),
                "net_pnl_inr": round(float(r["net_pnl_inr"]), 2),
            }
            for sec, r in sec_g.head(8).iterrows()
        }
        exit_reasons = trades["exit_reason"].value_counts().to_dict()

    rej_counts = rejected["reason"].value_counts().to_dict() if not rejected.empty else {}

    return {
        "portfolio": {
            "calendar_start": eq["date"].iloc[0],
            "calendar_end": eq["date"].iloc[-1],
            "calendar_days": int(len(eq)),
            "initial_capital": initial_capital,
            "final_equity": round(final_eq, 2),
            "net_return_pct": round(net_ret_pct, 2),
            "benchmark_return_pct": round(bench_ret_pct, 2),
            "exposure_matched_bench_pct": round(exp_matched_bench_pct, 2),
            "excess_return_pct": round(net_ret_pct - bench_ret_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "positive_months": f"{pos_months}/{tot_months}",
            "bootstrap_95ci_return_pct": [round(float(ci_low), 2), round(float(ci_high), 2)],
            "avg_intraday_utilization_pct": round(avg_intraday_util, 2),
            "max_intraday_utilization_pct": round(max_intraday_util, 2),
            "avg_eod_overnight_exposure_pct": round(avg_eod_exp, 2),
            "max_eod_overnight_exposure_pct": round(max_eod_exp, 2),
            "avg_reserved_cash_pct": round(avg_cash_res, 2),
            "turnover_multiple": round(total_turnover / initial_capital, 2),
            "total_fees_inr": round(total_fees, 2),
        },
        "reconciliation": recon,
        "trades": trade_stats,
        "by_exit_year": yearly,
        "top_sectors": sector_top,
        "exit_reasons": exit_reasons,
        "rejected_signals": rej_counts,
    }


def compute_calibration_metrics(
    y_true_binary: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60),
) -> dict[str, object]:
    """Compute Brier score vs climatology baseline and precision by threshold."""
    base_rate = float(np.mean(y_true_binary))
    climatology_brier = base_rate * (1.0 - base_rate)
    brier = float(np.mean((y_prob - y_true_binary) ** 2))
    skill_score = 1.0 - (brier / climatology_brier) if climatology_brier > 0 else 0.0
    by_thresh = {}
    for th in thresholds:
        mask = y_prob >= th
        n = int(mask.sum())
        prec = round(float(y_true_binary[mask].mean() * 100.0), 2) if n > 0 else None
        by_thresh[str(th)] = {"n": n, "precision_pct": prec}
    return {
        "base_rate_pct": round(base_rate * 100.0, 2),
        "brier_score": round(brier, 5),
        "climatology_brier": round(climatology_brier, 5),
        "brier_skill_score": round(skill_score, 4),
        "precision_by_threshold": by_thresh,
    }
