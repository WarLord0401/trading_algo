# Project Baseline & Status (as of 2026-12-10)

## 1. Original Scope & Goal
Defined in `base_plan.md` and refined for your specific workflow:
1. **Two-Path Decision Objective:**
   - **Held Stocks (`portfolio_holdings`) → Short / Exit Risk Detection** (distinguishing F&O-eligible stocks for multi-day short/hedge vs. cash-only CNC exit / intraday MIS short).
   - **Non-Held Stocks (`Nifty 500`) → Rise Potential Discovery** (5-day swing & intraday catalyst candidates).
2. **Architecture & Resource Constraints (`base_plan.md`):**
   - Local SQLite database under **1–2 GB**, CPU training under **15 minutes**, tabular gradient boosting + pretrained NLP (`FinBERT`) inference, and realistic **0.15% round-trip slippage** in validation.
3. **5-MVP Roadmap (`base_plan.md`):**
   - **MVP 0:** Clean Data Foundation (universe, 5y daily OHLCV + macro, exposure mapping, RSS ingestion).
   - **MVP 1:** Historical Event-Study Engine (statistical validation per pillar).
   - **MVP 2:** NLP Event Scoring + Walk-Forward Gradient Boosting Model.
   - **MVP 3:** Automated Live Paper-Trading Simulator (`₹10L` ledger, 9:12 AM gap filter, SL/TP).
   - **MVP 4:** Intraday Opening-Window WebSockets, FII/DII + Delivery %, Alternative Data & Portfolio Packaging.

---

## 2. What Has Been Done (Implemented & Verified)

### A. Database & Data Ingestion (`data/market_intel.db` — **649.84 MB**)
| Table | Verified Rows | Coverage / Notes |
| :--- | ---: | :--- |
| `instruments` | **2,651** | All NSE equities + 4 portfolio ETFs (`500` Nifty 500 active, `218` F&O-eligible) |
| `portfolio_holdings` | **13** | ICICI Direct + Dhan holdings aggregated (`data/portfolio.csv`) |
| `entity_exposure` | **505** | Sector, crude/USD/rate sensitivities & policy tags (`data/entity_exposure.csv`) |
| `market_daily` | **562,798** | 5-year daily OHLCV + `adj_close` (`2021-12-09` → `2026-12-09`) |
| `macro_daily` | **8,794** | 5-year daily `^NSEI`, `^INDIAVIX`, `^GSPC`, `INR=X`, `BZ=F`, `GC=F`, `^TNX` |
| `intraday_15m` | **746,127** | 60-day 15-minute OHLCV (`502` tickers + Dec 10 live pulls) |
| `events_log` | **8,454** | 2022–2026 historical (Google News RSS) + live RSS/Reddit across 5 pillars |
| `event_stock_links` | **261,988** | Direct + macro-exposure links (`15:30 IST` cutoff, zero look-ahead bias) |
| `daily_features` | **562,798** | 30 engineered features + `headlines_by_time` JSON dictionary |
| `intraday_15m_features` | **745,442** | 60-day 15-minute trend log + news sequence (`13,685` bars with news) |

* **Key Ingestion Scripts (`src/ingest/`):** `instruments.py`, `portfolio.py`, `market_data.py`, `intraday_data.py`, `entity_exposure.py`, `news_scraper.py`, `historical_news.py`, `run_live_poller.py`.

### B. Event Study, Feature Engineering & EDA (`src/pipeline/` & `analysis/`)
* `src/pipeline/map_news_to_stocks.py` — direct entity + `entity_exposure` routing, personal-finance noise filter, IST `15:30` alignment.
* `src/pipeline/event_study.py` — proved statistical edge on `policy_corporate` (Bullish $t=+3.74$, Bearish $t=-3.06$) and Bearish `sentiment` (`64.2%` win, $t=-6.54$).
* `src/pipeline/build_features.py` — 30 daily features: returns, 60d Beta abnormal returns, RVOL, RSI-14, SMA 20/50/200 distances, 20d/252d high distances, candle wicks/body, Golden/Death cross ratio, ATR-14%, sector relative 5d strength, News × MA interactions, ex-dividend/split flag (`div_adj_flag`), and FinBERT decayed scores.
* `src/pipeline/build_intraday_features.py` — 15-minute sequence features (`overnight_gap_pct`, `vwap_dev_pct`, intraday momentum, 15m news sequence).
* `src/pipeline/scanner.py` & `src/pipeline/analyze.py` — CLI scanners (`--ticker`, `--mode hold|portfolio|intraday`).
* `analysis/database_eda_and_cleaning.ipynb` — verified EDA, `.describe()` audit, outlier cleaning, and trend/marker plots.

### C. Two-Model ML System (`src/models/`)
* **Model 1 — News Sentiment (`src/models/news_sentiment.py`):** Evaluated Keyword Baseline vs. Walk-Forward TF-IDF vs. pretrained **`ProsusAI/finbert`**. Selected **FinBERT** (`65.5%` Bearish Day-1 win rate, `-2.117%` AR1d, $t=-6.87$, zero leakage) and applied it across `events_log`.
* **Model 2 — Market Trend (`src/models/train_lgbm.py` & `src/models/tune_model.py`):**
  * Saved in `models/lgbm_daily_swing.joblib` (`HistGradientBoostingClassifier`, tuned on 2025 validation: `max_iter=400`, `learning_rate=0.03`, `max_leaf_nodes=31`, `min_samples_leaf=300`, `l2_regularization=10.0`, `prob_thresh=0.55`).
  * **Untouched 2026 Holdout (30 features, after `0.15%` slippage):** Long (`Rise`) **`57.9%` win rate, `+1.212%` net 5d AR** (`n=1,488`). Broad Short (`Fall`) alone remained negative (`48.9%` win), confirming shorts should pair `P(Fall)` with Bearish FinBERT / direct news.
  * **Track B 15m Model (`models/lgbm_intraday_15m.joblib`):** Built and tested on 60d data; not yet net-profitable after `0.15%` slippage (`-0.142%`), kept for ongoing data collection.

### D. Dynamic Web App & Testing Suites (`src/app/` & `test/`)
* **Dynamic Local Predictor (`src/app/server.py`, `src/app/index.html`):** Runs at `http://127.0.0.1:8765` with date/horizon (`1D`, `5D`, `1M` max), universe (`Portfolio`, `Nifty 50`, `Nifty 500`), probability filter, Plotly charts, and top-right **Live Refresh** (pre-loaded `FinBERT` + live 15m prices in `~11s`).
* **Nifty 50 Dec 9 Test (`test/nifty50/backtest_dec9.py`):** Interactive HTML comparison (`dec9_nifty50_backtest.html`).
* **Isolated Dec 3–9 Sandbox (`test/sandbox/run_sandbox.py`):** Cloned `sandbox.db` frozen at Dec 2 and replayed 15m ticks Dec 3–9 (`5/9` wins, `55.6%`, `₹+124.34` net; `5/6` Portfolio Shorts profitable).
* **Live Dec 10 Tracker (`test/live_dec10/live_tracker.py`):** Froze Dec 10 morning predictions and tracked live 10:00–10:15 IST (`10/15` = `66.7%` hit rate, `2/2` Top Rise calls led by `STLTECH +2.70%`, `₹+104.55` 1-qty intraday PnL).

---

## 3. Active Remaining Plans (`plans/` & `base_plan.md`)
All completed phase plan docs have been removed. Only active/unimplemented plans remain:
1. **`plans/next_quant_features_plan.md`** *(partially done)* — Remaining: **NSE Delivery %** (Bhavcopy), **FII/DII Net Cash Flows**, and automated **9:12 AM Pre-Open Gap Filter**.
2. **`plans/historical_context_correlation_plan.md`** *(next)* — **10-year + 2020 COVID shock backfill**, **Hybrid Historical Event-Analog Engine** (`TF-IDF` + `FinBERT` embeddings + ±2d surrounding news & sector outcomes), and **60d rolling empirical macro correlations**.
3. **`base_plan.md` MVP 3 & MVP 4** — Persistent **`₹10,00,000` automated paper-trading ledger** (30–60 day forward log), **Dhan/AngelOne WebSocket opening-window**, and **SHAP explainability**.
