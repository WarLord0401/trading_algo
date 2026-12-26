# Plan: Historical Event-Analog Context & Cross-Market Correlation Engine

## 1. Why Current Models Miss Historical Analogs

Right now, `FinBERT` compresses a headline into two numbers (`polarity`, `surprise_score`) and drops the topic (`virus outbreak`, `tariff`, `crude spike`, `RBI surprise`, `scandal`). So when a "new virus outbreak" headline breaks today, the model does not look back at how Indian sectors and stocks reacted during past outbreaks or shocks.

---

## 2. Three Upgrades to Add Historical Memory & Correlations

### Upgrade A: 10-Year Market + Major Shock News Backfill (Includes 2020 COVID)

- **Why:** Current `market_daily` and `events_log` start in **`Dec 2021 / Jan 2022`** (5 years), so **2020 COVID crash** data is missing.
- **HOW:**
  1. Run `backfill_macro(period="10y")` and `backfill_equities(period="10y")` (~60 MB extra in SQLite) to capture 2016–2026 market history (including COVID Feb–May 2020, 2018 IL&FS crisis, 2022 Russia–Ukraine crude shock).
  2. Backfill `2020–2021` Google News RSS headlines for pandemic/lockdown/RBI/macro/Nifty/portfolio shocks into `events_log`.

### Upgrade B: Hybrid Historical Event-Analog Engine (`src/models/historical_analog.py`)

- **Vector Index:** Index every headline in `events_log` using **Hybrid Similarity** (`0.5 * TF-IDF cosine` + `0.5 * FinBERT [CLS] embedding cosine`, stored compactly in `models/event_analog_index.joblib`).
- **Retrieval (Zero Look-Ahead):**
  - Given today's headline (or custom query like `"virus outbreak"`), retrieve the **top $K=15$ most similar historical dates** (`effective_trade_date < today - 7 days`), along with **±2 days of surrounding headlines** so full event context is captured.
- **Outcome & Correlation Calculation:**
  - Pull actual `abnormal_return_1d` and `fwd_ar_5d` across those $K$ analog dates for:
    1. **Every Sector** (e.g., `Healthcare` vs. `Consumer Services` / `Aviation` / `Financial Services` during outbreaks).
    2. **Every Specific Stock** (your 13 holdings + Nifty 500).
- **New ML Features Added to Model 2 (`daily_features`):**
  - `hist_analog_ar1d` (weighted mean Day-1 abnormal return on similar historical sector/stock events)
  - `hist_analog_ar5d` (weighted mean 5-day abnormal return on similar historical events)
  - `hist_analog_win_pct` (% of similar historical events that moved upward)

### Upgrade C: Rolling Empirical Macro Correlations (`daily_features`)

- Compute 60-day rolling correlations between each stock and key macro drivers (`corr_brent_60d`, `corr_usdinr_60d`, `corr_vix_60d`, `corr_sp500_60d`) so overnight global moves map using each stock's measured empirical relationship rather than static assumptions.

---

## 3. UI Integration (`src/app/server.py` + `index.html`)

- Add a **"Historical Event Analogs & Sector Impact"** search/panel in the web UI:
  - Automatically shows which past dates matched today's breaking news (with surrounding ±2-day context and actual sector/stock returns).
  - Lets you type any hypothetical headline (e.g. `"new virus outbreak in Asia"` or `"Brent crude surges 8%"`) to see the closest historical matches and which stocks rallied vs. crashed.

---

## 4. Implementation Order

1. **Step 1:** Run `10y` backfill on `macro_daily` & `market_daily` + `2020–2021` shock news backfill (COVID, lockdowns, RBI emergency cuts).
2. **Step 2:** Build `src/models/historical_analog.py` (hybrid TF-IDF + FinBERT index) and verify a test query (`"new virus outbreak"`).
3. **Step 3:** Add `hist_analog_*` & rolling macro correlation columns to `build_features.py`, re-tune Model 2 (`tune_model.py`), and wire the Analog Panel into `server.py` + `index.html`.
