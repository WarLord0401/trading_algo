
**TL;DR:** Build this in **5 incremental MVPs** starting with a 30-stock daily event-study engine before adding ML or live paper trading. Keeping your SQLite database under **1–2 GB** and training under **5–15 minutes on a standard CPU** is straightforward if you store stripped text + tabular features (no raw HTML) and use **LightGBM** + pretrained NLP/API calls instead of training deep neural networks from scratch.

---

### Part 1: Trading Concepts Explained (What Happens When an Event Hits)

Before writing trading rules, you need clarity on the mechanics of how traders actually turn news into orders on the Indian market (NSE).

#### 1. Core Position Types: Long vs. Short

* **Going Long (Buying):** You expect a stock to **rise** (e.g., semiconductor FAB approved → buy Dixon Tech at ₹15,000, sell later at ₹16,000 → ₹1,000 profit).
* **Short Selling (Shorting):** You expect a stock to **fall** (e.g., major corporate governance scandal → sell shares you *don't own* first at ₹500, then buy them back later at ₹450 → ₹50 profit).
* **How Shorting Works on NSE India (Critical Rules):**
  * **Intraday Shorting (MIS):** Retail traders can short any eligible stock on the cash market, *only* if you buy it back (**square off**) before market close the same day—otherwise your broker auto-closes it around 3:15–3:20 PM.
  * **Overnight / Multi-Day Shorting:** You **cannot** leave a normal cash-market short open overnight in India (naked short selling is banned and causes heavy exchange auction penalties). To hold a short for days/weeks, traders either borrow shares via NSE's **SLB (Securities Lending & Borrowing)** mechanism or use **Futures & Options (F&O)** contracts.
  * **Short Squeeze:** If many traders short a stock on bad news, but the price unexpectedly rallies, shorts panic-buy to cap their losses—which pushes the price up even faster.

#### 2. Holding Styles: Intraday (MIS) vs. Delivery (CNC)

* **Delivery (CNC - Cash and Carry):** You pay 100% of the stock's value, shares enter your Demat account on **T+1** (next working day), and you can hold for days, months, or years with zero daily deadline. *Best for your early MVPs.*
* **Intraday (MIS - Margin Intraday Square-off):** Brokers give you **leverage** (margin) so you can control a larger position with less cash, but all trades must close the same day—magnifying both gains and losses.

#### 3. Order Execution & Risk Terms Your Algo Must Model

* **Market Order vs. Limit Order:** A **Market Order** executes immediately at whatever price is available (fast, but risks bad fills during news spikes). A **Limit Order** sets the exact worst price you accept (safe price, but might not fill if the stock rockets away).
* **Bid-Ask Spread & Slippage:** The gap between the highest buyer price (bid) and lowest seller price (ask). During breaking news, spreads widen, and your order fills slightly worse than the last traded price—that hidden cost is **slippage** (always deduct **0.10%–0.15%** per trade in your simulator).
* **Stop-Loss (SL) & Take-Profit (TP):** Automatic exit rules. If you buy at ₹100 with a 2% Stop-Loss (₹98), your algo exits automatically if wrong, preventing a single bad prediction from wiping out your account.
* **Circuit Limits (Upper / Lower Circuit):** NSE caps how much a non-F&O stock can move in a day (typically 5%, 10%, or 20%). If terrible news hits a stock and it locks at its **Lower Circuit**, there are only sellers and zero buyers—you are trapped and cannot exit until the next day.

#### 4. Minute-by-Minute Walkthrough: What Happens When Overnight News Breaks

Suppose at **2:00 AM IST**, a Middle East conflict escalates and Brent Crude jumps **+6%**:

* **8:45 AM IST (Your Algo's Cutoff):** Your scraper ingests the news, sees `brent_crude +6%`, and queries `entity_exposure`—flagging **ONGC** (upstream oil producer: *bullish*) and **Asian Paints / IndiGo** (crude-heavy input costs: *bearish*).
* **9:00 AM – 9:12 AM IST (NSE Pre-Open Call Auction):** Institutional desks and traders submit buy/sell orders before regular trading starts. Under NSE's updated pre-open framework, both market and limit orders enter from **9:00–9:05 AM**, limit-only orders from **9:05–9:10 AM**, and the exchange computes the **Equilibrium Opening Price** between **9:10–9:12 AM**.
* **9:15 AM IST (The Gap Open):** IndiGo doesn't open at yesterday's ₹4,500—it **gaps down** straight to ₹4,320 (-4%). *Crucial trap:* If your algo blindly shorts at 9:15 AM, you are late; the easy money was already captured in the gap.
* **9:15 AM – 9:45 AM IST (Two Possible Reactions):**
  * **Continuation:** Institutional funds keep dumping → price breaks below the first 15-minute low → intraday shorts pile in.
  * **Fade / Profit-Booking:** Early bears buy back their positions to lock in profits → price bounces from ₹4,320 back to ₹4,400, trapping late retail shorters.
* **Days $t+1$ to $t+5$ (Post-Event Drift):** Slow-moving mutual funds and global funds rebalance over several days—this slower **swing drift** is much easier for a non-HFT Python model to capture reliably than the 9:15 AM chaos.

---

### Part 2: Staying Within Your Constraints (1–2 GB DB & <30 Min Training)

#### 1. Storage Budget (Why SQLite Easily Stays Under 1.5 GB)

* **Daily Market + Macro Table (50–100 stocks × 10 years):** ~250,000 rows → **~40 MB**.
* **News & Events Log (500 headlines/day × 5 years):** ~900,000 rows → **~500 MB** (strictly store headline + 500-char cleaned summary + JSON tags; **never** store raw HTML).
* **Intraday 5-Min Opening Window (9:15–10:30 AM, 50 stocks × 2 years):** ~375,000 rows → **~100 MB**.
* **SQLite Indexes + FTS5 Search + Paper-Trade Logs:** **~250 MB**.
* **Total Footprint:** **~0.9 GB to 1.3 GB** (well inside your 2 GB ceiling). Run `VACUUM;` monthly and archive raw historical bulk CSVs as compressed `.parquet` files.

#### 2. Compute Budget (Why Training Takes 2–15 Minutes on CPU)

* **Zero local LLM training:** Never fine-tune an LLM locally. Use **API calls (Gemini Flash)** or a small pretrained **FinBERT** model purely for *inference* to turn text into numbers (`polarity`, `surprise_score`, `pillar`).
* **Use Tabular Gradient Boosting (`LightGBM` or `XGBoost`):** Once news is converted into numerical columns and joined with `market_daily`, your dataset is just a clean tabular matrix.
* **Actual CPU training speed:** Training a `LightGBM` model on 250,000 rows with 40 features takes **~20 to 60 seconds** on a standard laptop CPU, and a full rolling **Walk-Forward Cross-Validation** across 5 years finishes in **under 10 minutes**.

---

### Part 3: Phased Implementation Plan (Small MVPs → Full System)

#### MVP 0 (Week 1): The Clean Data Foundation

* **Goal:** Build a reliable, automated local database without writing a single line of ML or trading logic yet.
* **Scope:** Track **30 liquid Nifty 50 / Nifty Next 50 stocks** spanning 6 event-sensitive sectors (IT, Oil/Energy, Defense, Banking, Electronics/PLI, Gold/Consumer).
* **Tasks:**
  * Run the `ingest_market_intel.py` script to backfill **5 years** of daily OHLCV + global macro (`S&P 500`, `USD/INR`, `Brent Crude`, `Gold`, `US 10Y`, `India VIX`).
  * Manually curate a rock-solid `entity_exposure` CSV for those 30 stocks (sector, crude sensitivity, US export %, policy tags).
  * Automate the daily RSS scraper at **8:45 AM IST** via Task Scheduler / cron so you start accumulating clean, timestamped live headlines every morning.
* **Exit Criteria:** `market_intel.db` < 100 MB, zero duplicate rows, 7 consecutive days of clean morning RSS ingestion.

#### MVP 1 (Weeks 2–3): Historical Event-Study Engine (Zero ML)

* **Goal:** Statistically verify *which* of your 16 event types actually move Indian stocks—and whether the move happens in the opening gap or over 5–20 days.
* **Tasks:**
  * Build a curated table of **40–50 major historical events** (2021–2026) with exact dates: US FOMC rate hikes, crude oil spikes (>4%/day), major Indian semiconductor/PLI/defense approvals, RBI surprises, and 5–10 corporate controversies.
  * Write a Python script (`event_study.py`) that calculates each stock's **60-day rolling Beta** ($\beta_i$) against Nifty 50 and computes **Abnormal Return ($AR$)** and **Cumulative Abnormal Return ($CAR$)** across windows: `gap_open`, `t+1`, `t+5`, and `t+20`.
* **Exit Criteria:** A summary table showing average CAR and statistical significance ($t$-stat) per event pillar. *Drop any signal category that shows zero statistical edge.*

#### MVP 2 (Weeks 4–5): 2-Stage Morning NLP + First ML Model

* **Goal:** Automate daily event scoring and train your first predictive model with zero look-ahead bias.
* **Tasks:**
  * **NLP Layer:** Build `score_news.py` to batch-process unprocessed rows in `events_log` using a fast first pass + SQL-RAG (injecting matching `entity_exposure` rows and the last 14 days of headlines for the same pillar) to output `polarity`, `surprise_score`, and `affected_tickers`.
  * **Feature Engineering:** For each `(date, ticker)`, create a clean tabular row combining:
    * Rolling 1-day, 3-day, and 7-day decayed news sentiment & surprise scores.
    * Overnight macro deltas (`sp500_ret`, `brent_ret`, `usdinr_ret`, `gold_ret`, `us10y_change`).
    * Market state (`india_vix`, 20-day volatility, 5-day momentum, volume ratio vs. 20-day average).
  * **Model Training (`LightGBM`):** Predict a 3-class target on **5-day forward Abnormal Return** (`+1` if > +1.5%, `-1` if < -1.5%, `0` otherwise) using strict **Walk-Forward Validation** (train on Years 1–3 → test on Year 4; train on Years 1–4 → test on Year 5; *never* shuffle time-series data).
* **Target Metrics:** Training time **< 5 minutes**, DB **< 400 MB**, backtest includes **0.15% round-trip slippage/brokerage**.

#### MVP 3 (Weeks 6–7): Live Paper-Trading Simulator (Fake Currency App)

* **Goal:** Run your model live on unseen future data every morning and build an immutable, verifiable track record.
* **Tasks:**
  * Add a `paper_portfolio` and `paper_trades` table to `market_intel.db` starting with **₹10,00,000 virtual capital**.
  * **Daily Automated Loop:**
    * **8:45 AM IST:** Scrape morning news → run NLP scorer → generate candidate Long/Short signals.
    * **9:12 AM IST:** Fetch NSE Pre-Open equilibrium price → **Gap Filter**: reject signals where the stock has already gapped >2.5% in your predicted direction (priced in).
    * **9:16 AM IST:** Log simulated entry orders (Long delivery for multi-day holds; Intraday-only shorts squared off at 3:15 PM to obey NSE rules) with automatic **2% Stop-Loss** and **5% Take-Profit** rules, max **5% capital per position**.
    * **3:35 PM IST:** Mark-to-market all open positions and log daily equity curve, Sharpe ratio, and max drawdown.
* **Exit Criteria:** 30–60 trading days of uninterrupted, timestamped forward-test logs with zero manual intervention.

#### MVP 4 (Weeks 8–10+): Intraday Window, Alternative Signals & Hire-Ready Packaging

* **Goal:** Upgrade timing precision and turn the project into a standout portfolio asset for quant/fintech hiring.
* **Tasks:**
  * **Intraday Opening Window:** Log 5-minute candles from **9:15 AM – 10:30 AM IST** via a free broker WebSocket (e.g., Dhan/AngelOne) and add **VWAP deviation** and **15-minute Opening Range Breakout** filters before entering trades.
  * **Alternative Data Expansion:** Add daily **FII/DII net flows**, **NSE Bhavcopy delivery %**, **GDELT** geopolitical conflict intensity, and **Google Trends / Reddit** retail buzz.
  * **Portfolio Packaging:** Build a clean **Streamlit** dashboard showing live equity curve vs. Nifty 50 benchmark, daily top macro catalysts, and SHAP feature-importance plots explaining *why* the model took each trade.
* **Target Metrics:** Total DB **1.0–1.8 GB**, weekly retraining **< 15 minutes**.

---

### One Honest Implementation Warning (Avoid Getting Stuck)

* **Do not build MVP 3's dashboard or MVP 4's intraday WebSockets before finishing MVP 1.** Just like the map animator, infrastructure is fun to code—but if you spend 3 weeks building a paper-trading UI before verifying in MVP 1 that your event features actually predict abnormal returns, you risk building a sleek wrapper around noisy signals.
