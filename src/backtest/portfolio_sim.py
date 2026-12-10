"""Phase 1.9A: Audited Capital-Constrained Historical Portfolio Simulator (₹10,00,000).

Enforces:
- Common evaluation calendar (start_date..end_date) including inactive days
- Exact rupee ledger reconciliation (final_equity - initial_capital == sum(realized_pnl) + unrealized_pnl)
- End-of-test liquidation (EOT_LIQ) so realized == total equity change
- Separate intraday peak exposure, EOD overnight exposure, and reserved cash
- Conservative intrabar SL-before-TP ordering, gap-through SL fills, circuit-lock guard
- Risk-budget position sizing and ATR-adaptive / close-confirmed stop policies (for 1.9B)
- Explicit 'DIRECTIONAL_PROXY' labeling when shorting is simulated without derivative chains
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimConfig:
    initial_capital: float = 1_000_000.0
    start_date: str | None = None
    end_date: str | None = None
    max_position_pct: float = 0.05
    max_positions: int = 20
    max_sector_pct: float = 0.25
    max_gap_pct: float = 2.5
    min_avg_turnover_inr: float = 10_000_000.0
    max_volume_participation: float = 0.01
    stop_loss_pct: float | None = -2.0
    take_profit_pct: float | None = 5.0
    atr_sl_mult: float | None = None
    atr_tp_mult: float | None = None
    close_confirmed_sl: bool = False
    risk_budget_pct: float | None = None
    hold_days: int = 5
    round_trip_cost_pct: float = 0.30
    allow_shorts: bool = False
    short_mode: str = "DIRECTIONAL_PROXY"


def _compute_sl_tp_pcts(sig_row: pd.Series, cfg: SimConfig) -> tuple[float | None, float | None]:
    sl_pct = cfg.stop_loss_pct
    tp_pct = cfg.take_profit_pct
    atr_pct = sig_row.get("atr_14_pct")
    if cfg.atr_sl_mult is not None and pd.notna(atr_pct) and float(atr_pct) > 0:
        sl_pct = -min(12.0, max(0.75, cfg.atr_sl_mult * float(atr_pct)))
    if cfg.atr_tp_mult is not None and pd.notna(atr_pct) and float(atr_pct) > 0:
        tp_pct = min(25.0, max(1.5, cfg.atr_tp_mult * float(atr_pct)))
    return sl_pct, tp_pct


def simulate_portfolio(
    signals_df: pd.DataFrame,
    market_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    cfg: SimConfig = SimConfig(),
) -> dict[str, object]:
    """Run chronological daily simulation with strict rupee accounting and common calendar."""
    mkt = market_df.sort_values(["ticker", "date"]).copy()
    mkt["turnover"] = mkt["close"] * mkt["volume"].fillna(0.0)
    mkt["avg_turnover_20d"] = mkt.groupby("ticker")["turnover"].transform(
        lambda s: s.rolling(20, min_periods=5).mean()
    )
    mkt_lookup = mkt.set_index(["date", "ticker"])

    all_dates = sorted(mkt["date"].unique().tolist())
    start_d = cfg.start_date or (
        signals_df["execution_date"].min() if not signals_df.empty else all_dates[0]
    )
    end_d = cfg.end_date or (
        signals_df["execution_date"].max() if not signals_df.empty else all_dates[-1]
    )
    sim_dates = [d for d in all_dates if start_d <= d <= end_d]

    if not sim_dates:
        return {
            "trades": pd.DataFrame(),
            "equity_curve": pd.DataFrame(),
            "rejected": pd.DataFrame(),
            "reconciliation": {"ok": True, "diff_inr": 0.0},
        }

    sig_by_exec = (
        {
            d: grp.sort_values("prob", ascending=False)
            for d, grp in signals_df.groupby("execution_date")
        }
        if not signals_df.empty
        else {}
    )

    bench_map = (
        benchmark_df.set_index("date")["close"].to_dict()
        if not benchmark_df.empty
        else {}
    )

    cash = float(cfg.initial_capital)
    open_positions: list[dict] = []
    closed_trades: list[dict] = []
    rejected_logs: list[dict] = []
    equity_rows: list[dict] = []
    total_turnover_inr = 0.0
    total_fees_inr = 0.0

    for d_idx, d in enumerate(sim_dates):
        is_last_day = d_idx == (len(sim_dates) - 1)
        day_traded_notional = 0.0

        # Start-of-day portfolio equity (before day d bars)
        sod_open_val = sum(
            p["notional"]
            * (1.0 + (((p["last_close"] / p["entry_price"]) - 1.0) * (1 if p["side"] == "LONG" else -1)))
            for p in open_positions
        )
        sod_equity = cash + sod_open_val

        # 1. Check exits on carried-over open positions using today's [Open, High, Low, Close]
        still_open = []
        carried_notional = sum(p["notional"] for p in open_positions)
        for pos in open_positions:
            t = pos["ticker"]
            if (d, t) not in mkt_lookup.index:
                pos["days_held"] += 1
                still_open.append(pos)
                continue

            bar = mkt_lookup.loc[(d, t)]
            o_px = float(bar["open"]) if pd.notna(bar["open"]) else float(bar["close"])
            h_px = float(bar["high"]) if pd.notna(bar["high"]) else float(bar["close"])
            l_px = float(bar["low"]) if pd.notna(bar["low"]) else float(bar["close"])
            c_px = float(bar["close"])

            prev_c = pos["last_close"]
            day_move_pct = abs((c_px / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
            circuit_locked = (h_px == l_px) and (day_move_pct >= 4.9)

            pos["days_held"] += 1
            pos["last_close"] = c_px
            entry_px = pos["entry_price"]
            side = pos["side"]
            sl_pct = pos["sl_pct"]
            tp_pct = pos["tp_pct"]

            exit_px = None
            exit_reason = None

            if not circuit_locked:
                if side == "LONG":
                    sl_px = entry_px * (1.0 + sl_pct / 100.0) if sl_pct is not None else None
                    tp_px = entry_px * (1.0 + tp_pct / 100.0) if tp_pct is not None else None
                    if cfg.close_confirmed_sl:
                        if sl_px is not None and c_px <= sl_px:
                            exit_px, exit_reason = c_px, "CLOSE_SL"
                        elif tp_px is not None and h_px >= tp_px:
                            exit_px, exit_reason = (o_px if o_px >= tp_px else tp_px), ("GAP_TP" if o_px >= tp_px else "TP")
                        elif pos["days_held"] >= cfg.hold_days:
                            exit_px, exit_reason = c_px, "TIME_5D"
                    else:
                        if sl_px is not None and o_px <= sl_px:
                            exit_px, exit_reason = o_px, "GAP_SL"
                        elif sl_px is not None and l_px <= sl_px:
                            exit_px, exit_reason = sl_px, "SL"
                        elif tp_px is not None and o_px >= tp_px:
                            exit_px, exit_reason = o_px, "GAP_TP"
                        elif tp_px is not None and h_px >= tp_px:
                            exit_px, exit_reason = tp_px, "TP"
                        elif pos["days_held"] >= cfg.hold_days:
                            exit_px, exit_reason = c_px, "TIME_5D"
                else:
                    sl_px = entry_px * (1.0 - sl_pct / 100.0) if sl_pct is not None else None
                    tp_px = entry_px * (1.0 - tp_pct / 100.0) if tp_pct is not None else None
                    if cfg.close_confirmed_sl:
                        if sl_px is not None and c_px >= sl_px:
                            exit_px, exit_reason = c_px, "CLOSE_SL"
                        elif tp_px is not None and l_px <= tp_px:
                            exit_px, exit_reason = (o_px if o_px <= tp_px else tp_px), ("GAP_TP" if o_px <= tp_px else "TP")
                        elif pos["days_held"] >= cfg.hold_days:
                            exit_px, exit_reason = c_px, "TIME_5D"
                    else:
                        if sl_px is not None and o_px >= sl_px:
                            exit_px, exit_reason = o_px, "GAP_SL"
                        elif sl_px is not None and h_px >= sl_px:
                            exit_px, exit_reason = sl_px, "SL"
                        elif tp_px is not None and o_px <= tp_px:
                            exit_px, exit_reason = o_px, "GAP_TP"
                        elif tp_px is not None and l_px <= tp_px:
                            exit_px, exit_reason = tp_px, "TP"
                        elif pos["days_held"] >= cfg.hold_days:
                            exit_px, exit_reason = c_px, "TIME_5D"

            if exit_px is not None:
                gross_ret_pct = ((exit_px / entry_px) - 1.0) * 100.0 * (1 if side == "LONG" else -1)
                cost_inr = pos["notional"] * (cfg.round_trip_cost_pct / 100.0)
                gross_pnl = pos["notional"] * (gross_ret_pct / 100.0)
                net_pnl = gross_pnl - cost_inr
                net_ret_pct = gross_ret_pct - cfg.round_trip_cost_pct

                cash += pos["notional"] + net_pnl
                day_traded_notional += pos["notional"] + gross_pnl
                total_fees_inr += cost_inr

                closed_trades.append(
                    {
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": d,
                        "ticker": t,
                        "sector": pos["sector"],
                        "side": side,
                        "prob": pos["prob"],
                        "entry_price": round(entry_px, 4),
                        "exit_price": round(exit_px, 4),
                        "notional": round(pos["notional"], 2),
                        "sl_pct": round(sl_pct, 2) if sl_pct is not None else None,
                        "tp_pct": round(tp_pct, 2) if tp_pct is not None else None,
                        "gross_ret_pct": round(gross_ret_pct, 4),
                        "cost_inr": round(cost_inr, 2),
                        "net_ret_pct": round(net_ret_pct, 4),
                        "net_pnl_inr": net_pnl,
                        "exit_reason": exit_reason,
                        "days_held": pos["days_held"],
                    }
                )
            else:
                still_open.append(pos)

        open_positions = still_open

        # 2. Size & enter new signals at T+1 Open (skip new entries on final EOT day)
        open_mtm = sum(
            p["notional"]
            * (1.0 + (((p["last_close"] / p["entry_price"]) - 1.0) * (1 if p["side"] == "LONG" else -1)))
            for p in open_positions
        )
        cur_equity = cash + open_mtm
        new_entry_notional_today = 0.0

        cands = sig_by_exec.get(d) if not is_last_day else None
        if cands is not None and not cands.empty:
            open_tickers = {p["ticker"] for p in open_positions}
            sector_exp: dict[str, float] = {}
            for p in open_positions:
                sector_exp[p["sector"]] = sector_exp.get(p["sector"], 0.0) + p["notional"]

            for _, sig in cands.iterrows():
                t = sig["ticker"]
                side = sig["side"]
                sec = str(sig.get("sector") or "Other")
                prob = float(sig["prob"])

                def _reject(reason: str) -> None:
                    rejected_logs.append(
                        {"execution_date": d, "ticker": t, "side": side, "prob": prob, "reason": reason}
                    )

                if side == "SHORT" and not cfg.allow_shorts:
                    _reject("SHORTS_DISABLED")
                    continue
                if side == "SHORT" and int(sig.get("is_fno", 0)) == 0:
                    _reject("NOT_FNO")
                    continue
                if t in open_tickers:
                    _reject("DUPLICATE_TICKER")
                    continue
                if len(open_positions) >= cfg.max_positions:
                    _reject("MAX_POSITIONS")
                    continue
                if (d, t) not in mkt_lookup.index:
                    _reject("NO_EXEC_BAR")
                    continue

                bar = mkt_lookup.loc[(d, t)]
                o_px = float(bar["open"]) if pd.notna(bar["open"]) else np.nan
                c_px = float(bar["close"]) if pd.notna(bar["close"]) else np.nan
                vol = float(bar["volume"]) if pd.notna(bar["volume"]) else 0.0
                avg_to = float(bar["avg_turnover_20d"]) if pd.notna(bar["avg_turnover_20d"]) else 0.0
                prev_c = float(sig["prev_close"]) if pd.notna(sig.get("prev_close")) else o_px

                if np.isnan(o_px) or o_px <= 0:
                    _reject("BAD_OPEN_PRICE")
                    continue
                if avg_to < cfg.min_avg_turnover_inr:
                    _reject("ILLIQUID")
                    continue

                gap_pct = ((o_px / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
                if (side == "LONG" and gap_pct > cfg.max_gap_pct) or (
                    side == "SHORT" and gap_pct < -cfg.max_gap_pct
                ):
                    _reject("GAP_FILTER")
                    continue

                sl_pct, tp_pct = _compute_sl_tp_pcts(sig, cfg)
                target_notional = min(cur_equity * cfg.max_position_pct, cash)
                if cfg.risk_budget_pct is not None and sl_pct is not None and abs(sl_pct) > 0:
                    risk_cap = (cur_equity * cfg.risk_budget_pct) / (abs(sl_pct) / 100.0)
                    target_notional = min(target_notional, risk_cap)

                max_by_vol = o_px * vol * cfg.max_volume_participation
                if max_by_vol > 0:
                    target_notional = min(target_notional, max_by_vol)
                if target_notional < 5_000.0 or target_notional > cash:
                    _reject("INSUFFICIENT_CASH_OR_LIQUIDITY")
                    continue
                if (sector_exp.get(sec, 0.0) + target_notional) > (cur_equity * cfg.max_sector_pct):
                    _reject("SECTOR_CAP")
                    continue

                cash -= target_notional
                day_traded_notional += target_notional
                new_entry_notional_today += target_notional
                open_tickers.add(t)
                sector_exp[sec] = sector_exp.get(sec, 0.0) + target_notional

                h_px = float(bar["high"]) if pd.notna(bar["high"]) else c_px
                l_px = float(bar["low"]) if pd.notna(bar["low"]) else c_px
                exit_px, exit_reason = None, None

                if side == "LONG":
                    sl_px = o_px * (1.0 + sl_pct / 100.0) if sl_pct is not None else None
                    tp_px = o_px * (1.0 + tp_pct / 100.0) if tp_pct is not None else None
                    if cfg.close_confirmed_sl:
                        if sl_px is not None and c_px <= sl_px:
                            exit_px, exit_reason = c_px, "DAY1_CLOSE_SL"
                        elif tp_px is not None and h_px >= tp_px:
                            exit_px, exit_reason = tp_px, "DAY1_TP"
                    else:
                        if sl_px is not None and l_px <= sl_px:
                            exit_px, exit_reason = sl_px, "DAY1_SL"
                        elif tp_px is not None and h_px >= tp_px:
                            exit_px, exit_reason = tp_px, "DAY1_TP"
                else:
                    sl_px = o_px * (1.0 - sl_pct / 100.0) if sl_pct is not None else None
                    tp_px = o_px * (1.0 - tp_pct / 100.0) if tp_pct is not None else None
                    if cfg.close_confirmed_sl:
                        if sl_px is not None and c_px >= sl_px:
                            exit_px, exit_reason = c_px, "DAY1_CLOSE_SL"
                        elif tp_px is not None and l_px <= tp_px:
                            exit_px, exit_reason = tp_px, "DAY1_TP"
                    else:
                        if sl_px is not None and h_px >= sl_px:
                            exit_px, exit_reason = sl_px, "DAY1_SL"
                        elif tp_px is not None and l_px <= tp_px:
                            exit_px, exit_reason = tp_px, "DAY1_TP"

                if exit_px is not None:
                    gross_ret_pct = ((exit_px / o_px) - 1.0) * 100.0 * (1 if side == "LONG" else -1)
                    cost_inr = target_notional * (cfg.round_trip_cost_pct / 100.0)
                    gross_pnl = target_notional * (gross_ret_pct / 100.0)
                    net_pnl = gross_pnl - cost_inr
                    net_ret_pct = gross_ret_pct - cfg.round_trip_cost_pct

                    cash += target_notional + net_pnl
                    day_traded_notional += target_notional + gross_pnl
                    total_fees_inr += cost_inr
                    open_tickers.remove(t)
                    sector_exp[sec] -= target_notional

                    closed_trades.append(
                        {
                            "signal_date": sig["signal_date"],
                            "entry_date": d,
                            "exit_date": d,
                            "ticker": t,
                            "sector": sec,
                            "side": side,
                            "prob": prob,
                            "entry_price": round(o_px, 4),
                            "exit_price": round(exit_px, 4),
                            "notional": round(target_notional, 2),
                            "sl_pct": round(sl_pct, 2) if sl_pct is not None else None,
                            "tp_pct": round(tp_pct, 2) if tp_pct is not None else None,
                            "gross_ret_pct": round(gross_ret_pct, 4),
                            "cost_inr": round(cost_inr, 2),
                            "net_ret_pct": round(net_ret_pct, 4),
                            "net_pnl_inr": net_pnl,
                            "exit_reason": exit_reason,
                            "days_held": 1,
                        }
                    )
                else:
                    open_positions.append(
                        {
                            "signal_date": sig["signal_date"],
                            "entry_date": d,
                            "ticker": t,
                            "sector": sec,
                            "side": side,
                            "prob": prob,
                            "entry_price": o_px,
                            "last_close": c_px,
                            "notional": target_notional,
                            "sl_pct": sl_pct,
                            "tp_pct": tp_pct,
                            "days_held": 1,
                        }
                    )

        # 3. End-of-test liquidation on final simulation day so realized == final_equity - initial_capital
        if is_last_day and open_positions:
            for pos in open_positions:
                px = pos["last_close"]
                gross_ret_pct = ((px / pos["entry_price"]) - 1.0) * 100.0 * (1 if pos["side"] == "LONG" else -1)
                cost_inr = pos["notional"] * (cfg.round_trip_cost_pct / 100.0)
                gross_pnl = pos["notional"] * (gross_ret_pct / 100.0)
                net_pnl = gross_pnl - cost_inr
                net_ret_pct = gross_ret_pct - cfg.round_trip_cost_pct
                cash += pos["notional"] + net_pnl
                day_traded_notional += pos["notional"] + gross_pnl
                total_fees_inr += cost_inr
                closed_trades.append(
                    {
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": d,
                        "ticker": pos["ticker"],
                        "sector": pos["sector"],
                        "side": pos["side"],
                        "prob": pos["prob"],
                        "entry_price": round(pos["entry_price"], 4),
                        "exit_price": round(px, 4),
                        "notional": round(pos["notional"], 2),
                        "sl_pct": round(pos["sl_pct"], 2) if pos["sl_pct"] is not None else None,
                        "tp_pct": round(pos["tp_pct"], 2) if pos["tp_pct"] is not None else None,
                        "gross_ret_pct": round(gross_ret_pct, 4),
                        "cost_inr": round(cost_inr, 2),
                        "net_ret_pct": round(net_ret_pct, 4),
                        "net_pnl_inr": net_pnl,
                        "exit_reason": "EOT_LIQ",
                        "days_held": pos["days_held"],
                    }
                )
            open_positions = []

        # 4. Separate intraday peak vs EOD overnight exposure (both capped <= 100% by market value / equity)
        eod_open_val = sum(
            p["notional"]
            * (1.0 + (((p["last_close"] / p["entry_price"]) - 1.0) * (1 if p["side"] == "LONG" else -1)))
            for p in open_positions
        )
        eod_equity = cash + eod_open_val
        intraday_peak_notional = carried_notional + new_entry_notional_today
        intraday_util_pct = (intraday_peak_notional / sod_equity * 100.0) if sod_equity > 0 else 0.0
        eod_util_pct = (eod_open_val / eod_equity * 100.0) if eod_equity > 0 else 0.0
        reserved_cash_pct = (cash / eod_equity * 100.0) if eod_equity > 0 else 100.0

        total_turnover_inr += day_traded_notional
        equity_rows.append(
            {
                "date": d,
                "cash": cash,
                "open_value": eod_open_val,
                "equity": eod_equity,
                "open_positions": len(open_positions),
                "intraday_utilization_pct": round(intraday_util_pct, 2),
                "eod_exposure_pct": round(eod_util_pct, 2),
                "reserved_cash_pct": round(reserved_cash_pct, 2),
                "day_turnover_inr": round(day_traded_notional, 2),
                "benchmark_close": bench_map.get(d),
            }
        )

    trades_df = pd.DataFrame(closed_trades)
    final_equity = equity_rows[-1]["equity"]
    equity_pnl = final_equity - cfg.initial_capital
    realized_pnl = float(trades_df["net_pnl_inr"].sum()) if not trades_df.empty else 0.0
    diff_inr = equity_pnl - realized_pnl
    assert abs(diff_inr) < 0.05, f"Ledger reconciliation failed: diff={diff_inr}"

    return {
        "trades": trades_df,
        "equity_curve": pd.DataFrame(equity_rows),
        "rejected": pd.DataFrame(rejected_logs),
        "total_turnover_inr": round(total_turnover_inr, 2),
        "total_fees_inr": round(total_fees_inr, 2),
        "short_mode": cfg.short_mode if cfg.allow_shorts else "DISABLED",
        "reconciliation": {
            "ok": abs(diff_inr) < 0.05,
            "initial_capital": cfg.initial_capital,
            "final_equity": round(final_equity, 2),
            "equity_pnl_inr": round(equity_pnl, 2),
            "realized_pnl_inr": round(realized_pnl, 2),
            "unrealized_pnl_inr": 0.0,
            "total_fees_inr": round(total_fees_inr, 2),
            "diff_inr": round(diff_inr, 6),
        },
    }
