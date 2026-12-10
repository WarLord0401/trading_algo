# Phase 1 Implementation Log & Verification Gates

Tracking incremental execution of Phase 1 (`plans/master_quant_roadmap.md`).

---

## Sub-Phase 1.1: Preserve V0 Baseline — ✅ COMPLETED

- **Git Commit:** `9eb04bfe3cab180440acd7c8a4414881a7a6200d`
- **Snapshot:** `baselines/v0/` (`market_intel_v0.db`, models, configs, predictions, `v0_manifest.json`).

## Sub-Phase 1.2: Point-in-Time Universe & Survivorship Bias Audit — ✅ COMPLETED

- **Files:** `src/db/schema.sql`, `src/ingest/lifecycle.py`
- **Findings:** `2,978` lifecycle rows (`327` delisted cataloged, `94` Nifty 500 post-2021 listings, `111` symbol changes, `907` pre-listing anomalies detected and excluded). Documented absence of historical Nifty 500 constituent add/drop snapshots (`is_retrospective_proxy = 1`).

## Sub-Phase 1.3: Universal Temporal Integrity Framework — ✅ COMPLETED

- **Files:** `src/pipeline/temporal.py`, `src/pipeline/build_features.py`, `src/models/train_hgb.py`, `src/models/train_lgbm.py` (wrapper), `tests/test_temporal_integrity.py`
- **Findings:** Explicit `available_at_utc`, `feature_cutoff_utc` (`08:45 IST` on `T+1`), `execution_date`, `label_end_date`; point-in-time US/commodity alignment (`21:00Z` / `02:30 IST` next day); executable `T+1 Open -> T+5 Close` targets (`fwd_abs_ret_5d`, `fwd_ar_5d`, `mae_5d`, `mfe_5d`, `tp_before_sl`); purged walk-forward (`2,180`–`2,420` overlapping rows purged per fold). Automated leakage-rejection tests pass.

## Sub-Phase 1.4: News Data Integrity & Clustering — ✅ COMPLETED

- **Files:** `src/pipeline/cluster_news.py`, `src/pipeline/map_news_to_stocks.py`
- **Findings:** Causal 48h clustering grouped `8,454` events into `8,147` unique clusters (`307` duplicates suppressed), classified scopes (`1,709` direct corporate, `535` sector, `6,210` macro), and added `prev_ticker` alias matching.

## Sub-Phase 1.5: Separate Trading Decisions — ✅ COMPLETED

- **Files:** `src/strategy/decision_policy.py`, `tests/test_decision_and_sim.py`
- **Findings:** Independent `BUY`, `HOLD`, `REDUCE`, `EXIT`, `SHORT`, `HEDGE`, `NO_TRADE`. `EXIT`/`REDUCE` apply to all holdings regardless of `is_fno`; `SHORT` independently gated; `EXIT` never auto-converts to `SHORT`.

## Sub-Phase 1.6: Capital-Constrained Portfolio Simulator (₹10L) — ✅ COMPLETED

- **Files:** `src/backtest/portfolio_sim.py`, `tests/test_decision_and_sim.py`
- **Findings:** Simulates `₹10,00,000` cash, 5% max position, 20 max positions, 25% sector cap, duplicate prevention, liquidity & 2.5% gap filters, realistic `0.30%` NSE delivery costs, gap-through SL & conservative SL-first ordering, daily MTM, and rejected-signal logging.

## Sub-Phase 1.7: Controlled Ablations & Mandatory Metrics — ✅ COMPLETED

- **Files:** `src/backtest/metrics.py`, `src/backtest/run_phase1_ablations.py`, `reports/phase1_ablation_results.json`
- **Findings:** Full audited 30-feature model returned `+9.10%` (`Sharpe 0.392`, `PF 1.096`, `95% CI [-13.36%, +42.05%]`) vs. Nifty 50 `+19.20%`, and underperformed `Tech-Only` (`+15.27%`, `Sharpe 0.611`, `PF 1.203`).

## Sub-Phase 1.8: Phase 1 Acceptance Gate Report — ✅ COMPLETED (Awaiting Review)

- **Report:** `reports/phase_1_audit_report.md`
- **Gate Status:** **HOLD — Model V1 NOT frozen; Phase 2 NOT started pending user review.**
