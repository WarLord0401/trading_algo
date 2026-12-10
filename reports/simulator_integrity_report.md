# Simulator Integrity & Accounting Audit Report (Phase 1.9A)

**Date:** 2026-12-10  
**Scope:** Root-cause audit and remediation of P0.1–P0.6 findings in `src/backtest/portfolio_sim.py` and `src/backtest/metrics.py` prior to Phase 1.9B–1.9E experiments.

---

## 1. Summary of Findings & Root Causes

| ID | Finding | Root Cause in Phase 1 Simulator | Remediation Implemented |
|----|---------|---------------------------------|-------------------------|
| **P0.1** | Low average utilization (`4.42%` / `2.88%`) vs high turnover (`122x` / `99x`), and `100.23%` max utilization on News-0.45 | Utilization was measured only at 15:30 EOD *after* 69.2% of trades exited intraday (`DAY1_SL`/`DAY1_TP`), and entry cost-basis was divided by lower EOD MTM equity on losing days. | Separated `intraday_utilization_pct` (`(carried_notional + new_entry_notional_today) / sod_equity`), `eod_overnight_exposure_pct` (`eod_open_val / eod_equity`), and `reserved_cash_pct` (`cash / eod_equity`). |
| **P0.2** | Benchmark returns differed across strategies (`+19.20%`, `+19.26%`, `+18.62%`, `+9.34%`) | `sim_dates` was derived from each strategy's own `[min_signal_date, max_signal_date]`. | Added `SimConfig.start_date` and `SimConfig.end_date` so every strategy uses the identical `2024-01-01` to `2026-12-09` (`726` trading days) calendar including inactive days. |
| **P0.3** | Portfolio equity vs yearly P&L mismatch (`₹970.40` Full, `₹1,762.73` Tech-Only) | Open positions at `max_sig_date` contributed unrealized MTM to `final_equity` while yearly realized trade P&L omitted them. | Added end-of-test liquidation (`EOT_LIQ`) on `sim_dates[-1]`, asserted `abs((final_equity - initial_capital) - realized_pnl) < 0.05`, and attributed yearly P&L strictly by `exit_date`. |
| **P0.4** | Target probability ambiguity (`P(AR_5D > 1.5%)` vs cash profit vs TP-before-SL) | Single `p_rise` threshold was interpreted loosely across targets. | Documented exact `HistGradientBoostingClassifier` class semantics and added distinct target calibration auditing (`P(AR_5D > 1.5%)`, `P(R_5D > C)`, `P(TP before SL)`) in Phase 1.9C. |
| **P0.5** | Unmatched random/momentum baselines (`2,893` vs `922` trades) | Baselines differed in trade frequency, entry dates, and exposure. | Scheduled multi-seed Matched Random, Matched Momentum, and Matched Mean-Reversion on identical entry dates, counts, liquidity, and execution rules in Phase 1.9E. |
| **P0.6** | Insufficient simulator test coverage (`6` tests) | Missing tests for gap-through stops, circuit locks, EOT liquidation, cash/fee conservation, deterministic replay, and ATR sizing. | Expanded `tests/test_decision_and_sim.py` (`7` comprehensive unit tests passing in `0.697s`). |

---

## 2. Reconciled Verification Results (`2024-01-01` to `2026-12-09`, `726` Calendar Days)

Executed via `src/backtest/portfolio_sim.py` and `src/backtest/metrics.py` (`round_trip_cost_pct = 0.30%`, `initial_capital = ₹10,00,000.00`):

| Metric | V0.9-Full (`P >= 0.55`) | V0.9-Tech (`P >= 0.55`) | News-0.45 (`P >= 0.45`) |
|--------|-------------------------|-------------------------|-------------------------|
| **Calendar** | `2024-01-01` .. `2026-12-09` (`726` days) | `2024-01-01` .. `2026-12-09` (`726` days) | `2024-01-01` .. `2026-12-09` (`726` days) |
| **Final Equity (₹)** | `10,89,336.26` | `11,51,774.76` | `5,89,634.20` |
| **Net Return (%)** | `+8.93%` | `+15.18%` | `-41.04%` |
| **Nifty 50 Benchmark (%)** | `+19.42%` | `+19.42%` | `+19.42%` |
| **Exposure-Matched Bench (%)** | `+2.38%` | `+1.79%` | `+8.34%` |
| **Realized P&L (₹)** | `89,336.26` | `1,51,774.76` | `-4,10,365.80` |
| **Unrealized P&L at EOT (₹)** | `0.00` | `0.00` | `0.00` |
| **Reconciliation Diff (₹)** | **`0.00`** (`ok=True`) | **`0.00`** (`ok=True`) | **`0.00`** (`ok=True`) |
| **Sum of Exit-Year P&L (₹)** | `89,336.25` (₹0.01 rounding) | `1,51,774.75` (₹0.01 rounding) | `-4,10,365.81` (₹0.01 rounding) |
| **Total Fees Paid (₹)** | `1,83,018.40` | `1,48,455.84` | `3,68,930.49` |
| **Avg Intraday Utilization (%)** | `12.26%` | `9.20%` | `42.95%` |
| **Avg EOD Overnight Exposure (%)** | `4.45%` | `2.88%` | `22.04%` |
| **Max EOD Overnight Exposure (%)** | `80.40%` | `75.20%` | **`100.00%`** |
| **Avg Reserved Cash (%)** | `95.55%` | `97.12%` | `77.96%` |
| **Trades / Win Rate / PF** | `1142` / `35.73%` / `1.095` | `923` / `38.14%` / `1.204` | `3073` / `30.10%` / `0.792` |

Note: `max_intraday_utilization_pct` (`458.86%` Full, `394.04%` Tech, `316.81%` News-0.45) reflects cumulative same-day gross entry notional when multiple positions enter and recycle cash intraday, whereas EOD overnight exposure never exceeds `100.00%`. Short-side simulations are explicitly tagged `short_mode = "DIRECTIONAL_PROXY"` (F&O-eligible directional short return proxy, not live futures margin/rollover simulation).

---

## 3. Automated Test Verification

Command: `.\venv\Scripts\python.exe -m unittest discover -s tests -v`  
Result: `Ran 7 tests in 0.697s - OK` (covering SL-first tie-breaking, sector caps, cash/fee conservation, EOT liquidation, rupee reconciliation, common calendar alignment, gap-through SL, circuit-limit lock, ATR risk-budget sizing, deterministic replay, duplicate ticker rejection, and missing bar rejection).
