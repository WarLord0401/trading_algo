# Master Quantitative Roadmap (Post-Audit & Phase 1 Amendments)

Adopted after reviewing the external quant audit and verifying our actual codebase + 2026 data in `market_intel.db`.

## Phase 1 Mandate & Amendments (Quantitative Integrity Audit)
**Objective:** Establish quantitative integrity, reproducibility, and realistic historical strategy performance — **not** to maximize win rate or preserve previously reported returns.

### Mandatory Sub-Phases & Acceptance Gate
1. **Sub-Phase 1.1 — Preserve V0 Baseline:** Snapshot current DB, models, feature list, predictions, configs, git commit, SHA-256 hashes, dataset cutoff, and known audit findings as **V0 — Unaudited Research Baseline** before modifying any file or data.
2. **Sub-Phase 1.2 — Point-in-Time Universe & Survivorship Bias:** Implement `universe_membership` and `instrument_lifecycle`, investigate historical Nifty 500 constituent/delisted/symbol-change data, document gaps honestly, and never fabricate membership records.
3. **Sub-Phase 1.3 — Universal Temporal Integrity Framework:** Add explicit observation, publication, availability, feature cutoff, prediction, and execution timestamps; fix US/commodity macro alignment; align 5-day research target to **`T+1 Open → T+5 Close`**; track separate `fwd_abs_ret_5d`, `fwd_ar_5d`, `mae_5d`, `mfe_5d`, `tp_before_sl`; implement purged chronological walk-forward validation; rename misleading `lgbm` artifacts to `HistGradientBoosting` (`hgb_*`) with compatibility wrappers; pass automated leakage-injection tests.
4. **Sub-Phase 1.4 — News Data Integrity:** Cluster duplicate articles covering the same underlying event; distinguish direct corporate, sector-wide, and macro events; enforce point-in-time clustering and text scoring.
5. **Sub-Phase 1.5 — Separate Prediction & Trading Decisions:** Implement independent `Buy`, `Hold`, `Reduce`, `Exit`, `Short`, `Hedge`, and `No-Trade` policies (`Exit/Reduce` for all holdings regardless of F&O; independent validation for `Short`; never auto-convert `Exit` into `Short`).
6. **Sub-Phase 1.6 — Capital-Constrained Historical Portfolio Simulator (₹10,00,000):** Cash accounting, overlapping positions, ranking, position/sector caps, no duplicate positions, realistic NSE transaction costs, liquidity filters, gap-aware `T+1 Open` execution, conservative intrabar SL/TP ordering, daily MTM, and rejected-signal logging.
7. **Sub-Phase 1.7 — Controlled Ablations & Mandatory Metrics:** Isolate each correction (macro timestamps, target alignment, purged validation, universe corrections, news deduplication); benchmark against random, momentum, tech-only, news-only, and Nifty 50; report full portfolio metrics (Net Return, Max Drawdown, Sharpe, Sortino, Profit Factor, Expectancy, Date-Clustered Expectancy, Block-Bootstrap CIs, Calibration/Brier, Yearly/Monthly/Sector/Regime splits, Turnover/Utilization/Concentration, Cost Sensitivity, CPU/RAM/DB footprint).
8. **Sub-Phase 1.8 — Phase 1 Acceptance Gate Report:** Submit comprehensive audit report (`reports/phase_1_audit_report.md`) for review **before** freezing Model V1 or starting Phase 2.

---

## Phase 1.9 (Authorized): Signal-to-Execution Alignment, Simulator Verification & Strategy Validation
**Objective:** Determine whether existing predictive signals can be converted into a statistically defensible, cost-resilient trading strategy without overfitting — before freezing Model V1 or beginning Phase 2.

- **Phase 1.9A — Simulator Integrity & Accounting Audit:** Reconcile equity, realized/unrealized P&L, intraday vs. EOD utilization, common benchmark calendar, EOT liquidation, fee accounting, derivative short proxy labeling, and expanded automated tests (`reports/simulator_integrity_report.md`).
- **Phase 1.9B — Signal-to-Execution Alignment:** Counterfactual recovery analysis of stopped-out trades + controlled execution experiments `E0–E7` (fixed, ATR-adaptive risk-sized, close-confirmed) on identical frozen predictions.
- **Phase 1.9C — Predictive Objective & Calibration Audit:** Separate `P(AR_5D > 1.5%)`, `P(R_5D > C)`, and `P(TP before SL)` with Brier scores vs. climatology baselines.
- **Phase 1.9D — Market Regime & Feature Isolation:** Separate stock vs. Nifty `SMA50` regimes, VIX percentiles, breadth, and news fusion tests `N0–N7` (confirmation, adverse veto, re-ranking).
- **Phase 1.9E — Benchmark & Statistical Validation:** Common-calendar Cash, Nifty 50, Nifty 500 Equal-Weight, Exposure-Matched, 10-seed Matched Random, Momentum, and Mean-Reversion baselines with paired block-bootstrap CIs.
- **Parallel Track — Frozen Prospective Shadow Logging:** Freeze `V0.9-Full` and `V0.9-Tech` research candidates (NOT Model V1) and record append-only prospective predictions & outcomes daily.

## Subsequent Phases (Gated Behind Phase 1.9 Review)
* **Phase 2:** Freeze audited Model V1 + execution policy and start persistent `₹10L` paper-trading ledger (60+ prospective trading days).
* **Phase 3:** Market Regime Intelligence (`Nifty 50/200 DMA`, `India VIX` percentiles, breadth, regime-split attribution).
* **Phase 4:** Additional Quantitative Data (**NSE Delivery %**, **FII/DII Net Cash Flows**, **9:12 AM Pre-Open Imbalance**, **20/60/120d lagged macro correlations**).
* **Phase 5:** Historical Event-Analog Engine (10-year shock curation + `TF-IDF`/`MiniLM`/`FinBERT` + macro/regime context + abstention).
* **Phases 6–7 (Later):** Full Portfolio Risk Engine & Intraday Execution.
