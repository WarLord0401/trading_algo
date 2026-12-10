# Phase 1.9 Strategy Validation & Signal-to-Execution Alignment Report

**Date:** 2026-12-10  
**Calendar:** `2024-01-01` to `2026-12-09` (`726` trading days, identical across all strategies & benchmarks)  
**Artifact Data:** [phase_1_9_experiment_results.json](file:///D:/predictor/reports/phase_1_9_experiment_results.json)  
**Simulator Integrity Audit:** [simulator_integrity_report.md](file:///D:/predictor/reports/simulator_integrity_report.md) (`diff_inr = 0.0` across all runs)  
**Frozen Research Candidates (NOT Model V1):** [v0_9_manifest.json](file:///D:/predictor/baselines/v0_9/v0_9_manifest.json) (`is_approved_v1 = false`)

---

## 1. Executive Summary

Phase 1.9 investigated why frozen models (`V0.9-Full` and `V0.9-Tech`) identified signals with `~+3.1%` 5-day cash returns yet captured only `+0.17%`–`+0.33%` per trade under the Phase 1 execution policy (`E0`: `-2%` fixed SL / `+5%` fixed TP).

**Key Findings:**
1. **Confirmed Objective Mismatch (`E0` 2% SL shakes out winners):** Counterfactual analysis of all `E0` stopped-out trades shows **`94.63%`** (`V0.9-Full`, `n=726`) and **`94.89%`** (`V0.9-Tech`, `n=567`) recovered above entry price within 5 trading days, and **`49.86%`** (`Full`) / **`50.79%`** (`Tech`) finished Day 5 net-profitable after `0.30%` costs.
2. **Execution Policy Fixes Alpha Capture & Cost Fragility:** Replacing `E0` with ATR-adaptive risk-budgeted execution (**`E5`: `1.5 × ATR` SL / `3.0 × ATR` TP, `0.10%` equity risk per trade**) raises `V0.9-Full` Sharpe from `0.380` to **`1.048`** (MaxDD `-2.40%`, PF `1.449`, 95% CI `[+1.05%, +23.28%]`) and `V0.9-Tech` Sharpe from `0.599` to **`0.912`** (MaxDD `-2.58%`, PF `1.405`), while cutting fees by `~84%` (`₹1,83,018` -> `₹29,835`) and keeping both models profitable even at `0.60%` round-trip costs.
3. **Genuine Stock-Selection Edge Over Matched Baselines:** On identical entry dates, trade counts, and `E5` execution rules, `V0.9-Tech` (`+8.10%`, Sharpe `0.912`) outperforms 5-seed Matched Random (mean `-0.32%`, Sharpe `-0.022`), Matched Momentum (`-1.35%`, Sharpe `-0.195`), Matched Mean-Reversion (`+0.77%`, Sharpe `0.114`), and Exposure-Matched Nifty 50 (`+0.77%`). Paired block-bootstrap 95% CI vs Matched Random (`[+2.27%, +17.66%]`) excludes zero.
4. **News & Macro Help Once Stops Breathe:** Under `E5`, `V0.9-Full` (`+11.35%`, Sharpe `1.048`) outperforms `V0.9-Tech` (`+8.10%`, Sharpe `0.912`). Moreover, filtering `V0.9-Tech` with adverse-news veto (`N6`: `news_score_3d >= -0.05`) lifts Sharpe to **`1.030`** (`95% CI [+0.47%, +19.19%]`), and positive news confirmation (`N5`: `news_score_3d > 0`, `n=146`) yields Sharpe **`1.213`** (`PF 2.763`, `WR 69.18%`).
5. **Why Total Return Still Trails Buy-and-Hold (`+8.10%`–`+11.35%` vs `+19.42%` Nifty 50 / `+19.89%` Liquid Cash):** `E5` with `0.10%` risk budget only deploys **`3.97%`–`5.69%`** average intraday capital (`~95.5%`–`96.9%` cash idle). Unhedged 100%-invested buy-and-hold comparisons are therefore apples-to-oranges unless idle cash earns liquid-fund yield or risk budget / utilization is scaled cleanly.

---

## 2. Phase 1.9B: Signal-to-Execution Alignment (Frozen OOS Predictions)

All `E0`–`E7` runs used the **exact same** purged walk-forward OOS predictions (`p_rise >= 0.55`, no retraining) on `2024-01-01..2026-12-09` at `0.30%` round-trip cost, with `reconciliation.diff_inr = 0.0` for every run.

### 2.1 Execution Policy Matrix (`E0`–`E7`)

| Policy | V0.9-Full Net Ret | Full Sharpe | Full MaxDD | Full PF | Full Avg Hold | V0.9-Tech Net Ret | Tech Sharpe | Tech MaxDD | Tech PF | Tech Avg Hold |
|--------|-------------------|-------------|------------|---------|---------------|-------------------|-------------|------------|---------|---------------|
| `E0` (`-2%` SL / `+5%` TP) | `+8.93%` | `0.380` | `-5.71%` | `1.095` | `1.56d` | `+15.18%` | `0.599` | `-5.44%` | `1.204` | `1.45d` |
| `E1` (`5d` Hold Only, Diag.) | `+82.74%` | `1.427` | `-10.27%` | `1.848` | `5.01d` | `+48.12%` | `1.112` | `-9.98%` | `1.637` | `5.00d` |
| `E2` (`+5%` TP Only, Diag.) | `+83.64%` | `1.538` | `-7.69%` | `1.928` | `3.25d` | `+65.68%` | `1.301` | `-8.57%` | `1.900` | `3.06d` |
| `E3` (`-2%` SL Only) | `+21.74%` | `0.690` | `-8.36%` | `1.219` | `2.55d` | `+15.20%` | `0.538` | `-9.81%` | `1.201` | `2.49d` |
| `E4` (`-4%` SL / `+8%` TP) | `+43.52%` | `0.907` | `-7.75%` | `1.306` | `2.72d` | `+34.90%` | `0.788` | `-9.98%` | `1.312` | `2.56d` |
| **`E5` (`1.5×ATR` SL / `3×ATR` TP, 0.1% Risk)** | **`+11.35%`** | **`1.048`** | **`-2.40%`** | **`1.449`** | `4.41d` | **`+8.10%`** | **`0.912`** | **`-2.58%`** | **`1.405`** | `4.36d` |
| `E6` (`2.0×ATR` SL / `4×ATR` TP, 0.1% Risk) | `+8.29%` | `0.975` | `-2.10%` | `1.461` | `4.72d` | `+6.29%` | `0.901` | `-2.07%` | `1.432` | `4.65d` |
| `E7` (Close-Confirmed `-2%` SL) | `+37.68%` | `0.843` | `-11.47%` | `1.278` | `3.40d` | `+27.78%` | `0.710` | `-14.82%` | `1.271` | `3.38d` |

### 2.2 Counterfactual Recovery Analysis of `E0` Stopped-Out Trades

| Metric | V0.9-Full (`n=726` SL trades) | V0.9-Tech (`n=567` SL trades) |
|--------|-------------------------------|-------------------------------|
| Recovered above entry within 5d | **`94.63%`** (`541` on Day 1) | **`94.89%`** (`425` on Day 1) |
| Ended Day 5 profitable after 0.30% cost | **`49.86%`** | **`50.79%`** |
| Reached original `+5%` TP within 5d | **`46.28%`** | **`46.91%`** |
| Mean `E0` realized net return vs Day-5 counterfactual | `-2.407%` vs **`+0.749%`** | `-2.431%` vs **`+0.602%`** |
| Mean additional adverse excursion after SL | `-4.361%` | `-5.028%` |
| **Low VIX (`<13`) Day-5 profitable %** | `29.31%` (`-1.901%` mean) | `32.76%` (`-2.623%` mean) |
| **High VIX (`>18`) Day-5 profitable %** | `53.10%` (`+2.086%` mean) | `65.38%` (`+3.096%` mean) |

**Diagnosis:** Tight `-2%` stops work poorly in Mid/High VIX because normal intraday noise shakes out `~95%` of entries that bounce back within 1–2 days; conversely, in Low VIX (`<13`), stopped-out trades do *not* recover (`-1.90%` to `-2.62%` Day-5 mean).

---

## 3. Phase 1.9C: Calibration & Objective Audit

Verified `clf.classes_ == [0, 1, 2]` (`0=Fall`, `1=Neutral`, `2=Rise`).

| Model / Target | Base Rate | Brier Score | Climatology Brier | Brier Skill Score (BSS) | Precision @ `P >= 0.55` |
|----------------|-----------|-------------|-------------------|-------------------------|-------------------------|
| `V0.9-Full` -> `P(AR_5D > 1.5%)` | `33.64%` | `0.22283` | `0.22325` | `+0.0019` | `50.77%` (`n=1,300`) |
| `V0.9-Tech` -> `P(AR_5D > 1.5%)` | `33.64%` | `0.22237` | `0.22325` | **`+0.0039`** | `50.29%` (`n=1,018`) |
| `V0.9-Tech` -> `P(R_5D > 0.30%)` | `45.15%` | `0.26074` | `0.24765` | `-0.0529` | `64.73%` (`n=1,018`) |
| `V0.9-Tech` -> `P(TP before SL)` | `19.86%` | `0.17609` | `0.15914` | `-0.1065` | `36.74%` (`n=1,018`) |
| *2025-26 Simple Logistic* -> `P(AR_5D > 1.5%)` | `33.01%` | `0.22091` | `0.22112` | `+0.0009` | `100.0%` (`n=1`) |
| *2025-26 Causal OOF Meta-Filter* -> `P(TP before SL)` | `19.14%` | **`0.15222`** | `0.15478` | **`+0.0165`** | `31.76%` (`n=85`) |

`p_rise` has positive skill for its trained target `P(AR_5D > 1.5%)` (4× the BSS of simple logistic regression) and ranks cash profitability (`64.73%` at `P>=0.55`), but is miscalibrated as a direct proxy for `P(TP before SL)` (`BSS = -0.1065`). A causal 2024-trained OOF logistic meta-filter restores positive BSS (`+0.0165`) for `P(TP before SL)`.

---

## 4. Phase 1.9D: Market Regime & News Isolation (`E5_atr_1_5_risk`)

### 4.1 Regime Sensitivity (`p_rise >= 0.55`)
- **Mean-Reversion Profile:** `80%` of signals occur when `stock <= SMA50` (`1,039/1,300` Full; `819/1,018` Tech) and `~75%–79%` occur in `Narrow` breadth (`<=50%` of stocks above SMA50), where 5-day raw returns average `+3.913%` (Full) and `+3.585%` (Tech).
- **Dead Zone (`Low VIX < 13`):** Mean 5-day cash return drops to **`+0.303%`** (Full, `n=116`) and **`+0.457%`** (Tech, `n=106`).

### 4.2 News Isolation (`N0`–`N7` under `E5_atr_1_5_risk`)

| Experiment | Net Return | MaxDD | Sharpe | PF | Win Rate | Trades | 95% Block-Bootstrap CI |
|------------|------------|-------|--------|----|----------|--------|------------------------|
| `N0` Tech-Only (`19` feats) | `+8.10%` | `-2.58%` | `0.912` | `1.405` | `54.83%` | `569` | `[-1.20%, +19.03%]` |
| `N1` Tech + Direct News | `+9.36%` | `-2.83%` | `0.981` | `1.396` | `53.82%` | `654` | `[-0.83%, +21.44%]` |
| `N2` Tech + Sector News | `+8.25%` | `-2.58%` | `0.934` | `1.419` | `55.03%` | `567` | `[-1.04%, +19.13%]` |
| `N3` Tech + Macro | `+10.55%` | `-2.98%` | `0.972` | `1.404` | `54.16%` | `746` | `[-0.45%, +23.65%]` |
| `N4` Full (`30` feats) | **`+11.35%`** | `-2.40%` | **`1.048`** | `1.449` | `53.35%` | `746` | **`[+1.05%, +23.28%]`** |
| `N5` Tech + `news_3d > 0` Confirm | `+5.82%` | **`-0.90%`** | **`1.213`** | **`2.763`** | **`69.18%`** | `146` | **`[+1.13%, +11.29%]`** |
| `N6` Tech + Adverse News Veto (`<-0.05`) | `+8.89%` | `-2.54%` | `1.030` | `1.482` | `55.58%` | `538` | **`[+0.47%, +19.19%]`** |
| `N7` Tech Re-ranked by News | `+8.10%` | `-2.58%` | `0.912` | `1.405` | `54.83%` | `569` | `[-1.20%, +19.03%]` |

---

## 5. Phase 1.9E: Benchmarks, Matched Baselines & Cost Stress (`2024-01-01`..`2026-12-09`)

| Strategy / Benchmark (`726` days) | Net Return | Sharpe | MaxDD | Avg Intraday Util |
|-----------------------------------|------------|--------|-------|-------------------|
| Cash (`0%`) / Liquid Fund (`6.5%` ann.) | `0.00%` / `+19.89%` | `-` | `-` | `0%` |
| Nifty 50 Buy-and-Hold | `+19.42%` | `-` | `-` | `100%` |
| Nifty 500 Equal-Weight B&H | `+54.04%` | `-` | `-` | `100%` |
| Exposure-Matched Nifty 50 (`V0.9-Tech E5`) | `+0.77%` | `-` | `-` | `~3.1%` EOD |
| **Matched Random (5-seed mean, `E5`)** | **`-0.32%`** | **`-0.022`** | `-` | `~8.3%` |
| **Matched Momentum (`E5`)** | **`-1.35%`** | **`-0.195`** | `-3.41%` | `5.15%` |
| **Matched Mean-Reversion (`E5`)** | **`+0.77%`** | **`+0.114`** | `-3.12%` | `4.00%` |
| **`V0.9-Tech` (`E5_atr_1_5_risk`)** | **`+8.10%`** | **`+0.912`** | **`-2.58%`** | `3.97%` |
| **`V0.9-Full` (`E5_atr_1_5_risk`)** | **`+11.35%`** | **`+1.048`** | **`-2.40%`** | `5.69%` |

- **Paired Block-Bootstrap 95% CIs:** `V0.9-Tech E5 - Matched Random (Seed 0)` = **`[+2.27%, +17.66%]`** (statistically significant outperformance); `V0.9-Tech E5 - Nifty 50 B&H` = `[-81.17%, +30.54%]` (due to `~96%` idle cash in `E5`).
- **Transaction-Cost Stress (`0.15%` -> `0.60%` round-trip):**
  - `V0.9-Full E0` collapses from `+18.87%` (`0.15%`) to `-8.38%` (`0.60%`).
  - `V0.9-Full E5` holds **`+12.93%` (`0.15%`) -> `+11.35%` (`0.30%`) -> `+9.79%` (`0.45%`) -> `+8.25%` (`0.60%`, Sharpe `0.774`, PF `1.313`)**.
  - `V0.9-Tech E5` holds **`+9.18%` (`0.15%`) -> `+8.10%` (`0.30%`) -> `+7.02%` (`0.45%`) -> `+5.96%` (`0.60%`, Sharpe `0.679`, PF `1.287`)**.

---

## 6. Parallel Shadow Logging & Next-Step Recommendation

- **Frozen Shadow Candidates:** `V0.9-Full` (`sha256: e5cf744b...`) and `V0.9-Tech` (`sha256: 0ac48312...`) frozen at `2026-12-03` cutoff (`534,208` rows, `is_approved_v1 = false`).
- **Initial Prospective Shadow Log:** `4,519` append-only rows logged for `2026-12-04`..`2026-12-10` in SQLite (`shadow_predictions`) and `reports/shadow_predictions.jsonl`.
- **Gate Status:** **Model V1 is NOT frozen and Phase 2 has NOT started.**  
- **Recommendation for User Review:** Promote **`V0.9-Full` (`N4`) or `V0.9-Tech + Adverse News Veto` (`N6`) paired with `E5` ATR-adaptive execution (`1.5×ATR` SL / `3×ATR` TP, risk-budgeted sizing, plus optional Low-VIX `<13` filter and idle-cash liquid-fund yield)** as the candidate V1 policy once prospective shadow logs accumulate sufficient live forward trades for sign-off.
