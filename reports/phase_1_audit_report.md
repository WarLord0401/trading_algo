# Phase 1 Quantitative Integrity & Engineering Audit Report

**Status:** Phase 1 Complete — **Awaiting Review (Model V1 NOT Frozen; Phase 2 NOT Started)**  
**Baseline Preserved:** `V0 — Unaudited Research Baseline` (`baselines/v0/`, Git commit `9eb04bfe3cab180440acd7c8a4414881a7a6200d`)

---

## 1. Executive Summary & Acceptance Gate Verdict

**Recommendation: DO NOT freeze the Full 30-Feature Model V1 or promote it to Phase 2 live paper trading as-is.**

Under strict point-in-time alignment, `T+1 Open → T+5 Close` executable targets, purged walk-forward splits, and a ₹10,00,000 capital-constrained simulator at realistic `0.30%` NSE round-trip costs (2024–2026):
1. **Full Audited Long (`P >= 0.55`)** returned **`+9.10%`** (`₹10,90,983.97`, Sharpe `0.392`, Profit Factor `1.096`), **underperforming Nifty 50 Buy-and-Hold (`+19.20%`) by `-10.10%`**, with a 95% block-bootstrap CI of **`[-13.36%, +42.05%]`** (statistically indistinguishable from zero), negative date-clustered expectancy (**`-0.076%`** mean, `-1.175%` median), and negative 2026 performance (**`-₹36,784.46`**, `29.2%` win rate).
2. **Tech-Only Ablation (`+15.27%`, Sharpe `0.611`, PF `1.203`) beat the Full 30-Feature model (`+9.10%`)**, proving that current macro + news features in this formulation **subtracted `-6.17%` portfolio return** relative to price/technical features alone.
3. **Why raw returns collapsed in realistic execution:** While raw `P >= 0.55` signals averaged `+3.134%` (`mfe_5d = +8.554%`), their average intrabar drawdown was **`mae_5d = -4.624%`** — causing the fixed **`-2.0%` Stop-Loss** to stop out **`726 / 1,142` (`63.6%`)** of trades (`562` on Day 1 alone), cutting win rate from `56.8%` (raw 5-day hold) down to **`35.73%`**.
4. **Independent Short-Only F&O (`+1.02%`, Sharpe `0.184`, CI `[-4.84%, +9.48%]`)** and **Portfolio Exit (`P_Fall >= 0.45`: `fwd_abs_ret_5d = +0.004%` vs Hold `-0.475%`)** do **not** yet show usable standalone edge.

---

## 2. Original Audit Findings & Resolution Status

| # | Original Audit Finding | Severity | Resolution Status | Exact Implementation Location |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Unaudited baseline not preserved | Critical | **Resolved** | `baselines/v0/v0_manifest.json`, Git `9eb04bf` |
| **2** | Survivorship bias & 907 pre-listing Yahoo rows | Critical | **Partially Resolved / Documented** | `src/ingest/lifecycle.py`, `src/pipeline/build_features.py` |
| **3** | Macro overnight timestamp leakage (`BZ=F`, `GC=F`, `INR=X`) | Critical | **Resolved** | `src/pipeline/temporal.py`, `src/pipeline/build_features.py` |
| **4** | Target at `Close(T)` instead of executable `Open(T+1) -> Close(T+5)` | Critical | **Resolved** | `src/pipeline/build_features.py` (`_compute_tp_sl_and_excursions`) |
| **5** | Unpurged walk-forward boundaries (5-day label overlap) | Critical | **Resolved** | `src/pipeline/temporal.py` (`purge_walk_forward_train`), `src/models/train_hgb.py` |
| **6** | Abnormal return != actual cash profit; missing MAE/MFE/TP-vs-SL | Critical | **Resolved** | `src/pipeline/build_features.py`, `src/backtest/portfolio_sim.py` |
| **7** | Exit/Reduce conflated with F&O Shorting | High | **Resolved** | `src/strategy/decision_policy.py` |
| **8** | Duplicate news articles inflating scores; no scope separation | High | **Resolved** | `src/pipeline/cluster_news.py`, `src/pipeline/map_news_to_stocks.py` |
| **9** | Misleading `lgbm_*` naming for `HistGradientBoostingClassifier` | Medium | **Resolved** | `src/models/train_hgb.py` + `src/models/train_lgbm.py` compatibility wrapper |
| **10** | No capital-constrained portfolio simulator or bootstrap/cost metrics | Critical | **Resolved** | `src/backtest/portfolio_sim.py`, `src/backtest/metrics.py`, `src/backtest/run_phase1_ablations.py` |
| **11** | 2026 holdout already inspected in V0 | High | **Mitigated (Reserved Forward)** | Prospective `2026-12-10+` reserved; no new tuning run on 2026 |

---

## 3. Before-vs.-After Metrics (V0 Unaudited vs. Audited Phase 1)

| Metric | V0 Unaudited (`2026` Row Avg) | Phase 1 Audited (`2024–2026` ₹10L Sim) | Phase 1 Audited (`2026` Only inside Sim) |
| :--- | :--- | :--- | :--- |
| **Target Definition** | `Close(T) -> Close(T+5)` AR | `Open(T+1) -> Close(T+5)` Cash + SL/TP | `Open(T+1) -> Close(T+5)` Cash + SL/TP |
| **Macro & News Cutoff** | Same-date merge (overnight leak) | Strict `available_at_utc <= T+1 08:45 IST` | Strict `available_at_utc <= T+1 08:45 IST` |
| **Cost Assumption** | `0.15%` flat | `0.30%` realistic delivery + gap/liquidity filters | `0.30%` realistic delivery |
| **Signals / Trades** | `1,488`–`1,844` unconstrained rows | `1,142` executed trades (`157` rejected) | `291` executed trades |
| **Win Rate** | `57.9%` (raw AR) | **`35.73%`** (with `-2%` SL / `+5%` TP) | **`29.2%`** |
| **Mean Trade Net Return** | `+1.212%` (5d AR) / `+1.915%` (cash) | **`+0.170%`** (date-clustered: **`-0.076%`**) | **`-0.221%`** (`-₹36,784.46`) |
| **Portfolio Net Return vs. Nifty** | Not simulated | **`+9.10%`** vs. Nifty **`+19.20%`** (`-10.10%` excess) | Negative (`-₹36,784`) |

---

## 4. Controlled Ablation Results (2024–2026, ₹10,00,000 Capital, `0.30%` Cost)

| Experiment | Trades | Win % | Net Return % | Benchmark % | Max DD % | Sharpe | Sortino | Profit Factor | Expectancy % | Date-Clustered Exp % | 95% Bootstrap CI % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Tech-Only Long (`P >= 0.55`)** | 922 | 38.07% | **+15.27%** | +19.26% | -5.44% | **0.611** | **0.807** | **1.203** | **+0.330%** | -0.140% | `[-6.80, +46.82]` |
| **Full 30-Feature Purged (`P >= 0.55`)** | 1,142 | 35.73% | **+9.10%** | +19.20% | -5.71% | 0.392 | 0.423 | 1.096 | +0.170% | -0.076% | `[-13.36, +42.05]` |
| **Full 30-Feature Unpurged (`P >= 0.55`)** | 1,224 | 33.74% | **+0.81%** | +19.51% | -12.28% | 0.081 | 0.076 | 1.006 | +0.034% | -0.053% | `[-27.22, +36.36]` |
| **Short-Only F&O (`P_Fall >= 0.55`)** | 291 | 35.74% | **+1.02%** | +9.34% | -2.60% | 0.184 | 0.129 | 1.046 | +0.074% | +0.026% | `[-4.84, +9.48]` |
| **News-Only Long (`P >= 0.55`)** | 223 | 24.22% | **-7.70%** | +19.43% | -8.52% | -1.123 | -0.402 | 0.573 | -0.741% | -0.470% | `[-15.42, -1.51]` |
| **News-Only Long (`P >= 0.45`)** | 3,053 | 29.97% | **-41.15%** | +18.62% | -41.78% | -1.526 | -1.345 | 0.791 | -0.337% | -0.418% | `[-60.92, -9.55]` |
| **Baseline: Random Selection** | 2,893 | 31.35% | **-41.81%** | +18.62% | -42.25% | -2.323 | -2.146 | 0.759 | -0.372% | -0.372% | `[-55.76, -21.00]` |
| **Baseline: Momentum 5d Top-5** | 3,048 | 26.31% | **-55.65%** | +18.62% | -55.52% | -4.584 | -4.212 | 0.685 | -0.531% | -0.551% | `[-63.16, -45.64]` |

### Additional Mandatory Diagnostics (Full Audited Long `P >= 0.55`)
* **Yearly Breakdown:** `2024`: `+₹77,134.94` (`38.6%` win, `+0.304%`/trade) | `2025`: `+₹49,663.09` (`36.9%` win, `+0.303%`/trade) | `2026`: **`-₹36,784.46`** (`29.2%` win, `-0.221%`/trade).
* **Monthly Consistency & Utilization:** `18/36` positive months; Avg Utilization **`4.42%`** (Max `78.49%`); Turnover **`122.17x`**; Avg Win `+4.768%` / Avg Loss `-2.385%`; Max Consecutive Losses `30`.
* **Regime Breakdown:**
  * `VIX < 15 (Low)`: `n=570`, `38.1%` win, `+0.341%` (`+₹95,742.95`)
  * `VIX 15–20 (Normal)`: `n=489`, `35.2%` win, `+0.104%` (`+₹22,570.27`)
  * `VIX > 20 (High)`: `n=83`, **`22.9%` win**, **`-0.607%` (`-₹28,299.65`)**
  * `Below SMA50`: `n=911`, `37.5%` win, `+0.320%` (`+₹142,001.51`) vs. `Above SMA50`: `n=231`, `28.6%` win, **`-0.419%` (`-₹51,987.94`)**
* **Calibration & Precision:** Abnormal Return `Brier = 0.22283` (`P >= 0.55` precision `50.77%`, `P >= 0.60` `55.26%`); Cash Return `Brier = 0.22313` (`P >= 0.55` precision `56.77%`, `P >= 0.60` `59.33%`).
* **Transaction-Cost Sensitivity:** `0.15%`: `+18.77%` (Sharpe `0.713`, PF `1.203`) | `0.30%`: `+9.10%` (Sharpe `0.392`, PF `1.096`) | `0.45%`: **`-0.02%`** (Sharpe `0.046`, PF `0.999`) | `0.60%`: **`-8.44%`** (Sharpe `-0.318`, PF `0.912`).
* **Rejected Signals:** `GAP_FILTER: 120`, `DUPLICATE_TICKER: 28`, `SECTOR_CAP: 7`, `ILLIQUID: 2`.
* **Portfolio Exit-Risk Evaluation (13 Holdings):** Exit-flagged rows (`N=705`, `P_Fall >= 0.45`) averaged `fwd_abs_ret_5d = +0.004%`, `fwd_ar_5d = -0.172%`, `mae_5d = -5.71%`; Hold rows (`N=6,792`) averaged `-0.475%`.

---

## 5. Automated Verification & Resource Measurements
* **Automated Test Suite (`python -m unittest discover -s tests -v`):** **6 / 6 tests PASSED** (`tests/test_temporal_integrity.py`, `tests/test_decision_and_sim.py`):
  1. `test_macro_us_vs_india_availability` — rejects US/commodity bars before `02:30 IST` next day.
  2. `test_rejects_injected_future_macro_observation` — confirms deliberate future macro bar injection is ignored.
  3. `test_purged_walk_forward_rejects_overlapping_labels` — confirms overlapping 5-day labels are dropped.
  4. `test_pipeline_rejects_future_news_and_pre_listing_rows` — confirms pre-listing prices excluded, post-cutoff news rejected, and duplicate articles clustered.
  5. `test_exit_never_auto_converts_to_short_and_applies_without_fno` — confirms independent decision separation.
  6. `test_conservative_sl_before_tp_and_sector_cap` — confirms SL-first intrabar tie-breaking and 25% sector cap rejection.
* **Measured Resource Footprint:**
  * SQLite DB (`data/market_intel.db`): **`686.11 MB`** (34.3% of 2 GB ceiling).
  * Peak RAM during full 9-fold ablation + simulations: **`1,700.8 MB`**.
  * Full 9-fold ablation runtime: **`919.79s`** (~15m 20s for 9 models + 10 sims; single model < 2m).

---

## 6. Remaining Limitations & Unresolved Risks
1. **Survivorship Bias (Retrospective Proxy):** `delisted.csv` (`327` stocks) is cataloged, and `907` pre-listing anomalies were removed, **but** complete historical Nifty 500 constituent add/drop snapshots and historical F&O inclusion dates are not freely available in structured CSV form (`universe_membership.is_retrospective_proxy = 1`). All 2022–2026 tests remain **current-universe retrospective research**.
2. **Google News RSS Reconstruction Caveat:** Historical Google News RSS queries reconstruct indexed articles rather than the exact real-time RSS stream visible on that morning (`~4–5` events/day, heavily macro-weighted).
3. **Stop-Loss vs. MAE Mismatch:** The fixed `-2.0%` SL stops out `63.6%` of trades inside normal 5-day noise (`mae_5d = -4.624%`) while breaking even only below `0.45%` round-trip cost.
4. **2026 Inspection Contamination:** 2026 was previously inspected during V0 development; only prospective data from `2026-12-10` onward is clean out-of-sample.

---

## 7. Reproducibility Manifest
* **V0 Commit:** `9eb04bfe3cab180440acd7c8a4414881a7a6200d` | **V0 Snapshot:** `baselines/v0/v0_manifest.json`
* **Key Phase 1 Files:** `src/ingest/lifecycle.py`, `src/pipeline/temporal.py`, `src/pipeline/cluster_news.py`, `src/pipeline/map_news_to_stocks.py`, `src/pipeline/build_features.py`, `src/models/train_hgb.py`, `src/models/train_lgbm.py`, `src/strategy/decision_policy.py`, `src/backtest/portfolio_sim.py`, `src/backtest/metrics.py`, `src/backtest/run_phase1_ablations.py`, `tests/test_temporal_integrity.py`, `tests/test_decision_and_sim.py`.
* **Raw Output Data:** `reports/phase1_ablation_results.json`.
