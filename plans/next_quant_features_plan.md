# Next Quant Parameters & Feature Upgrades Plan

## 1. News × Moving Average Interaction (Your Idea)
Adding explicit interaction features helps tree models separate **breakouts** from **"sell-the-bounce" traps**:
- `news_x_sma20 = news_score_7d * dist_sma20_pct`
- `news_x_sma50 = news_score_7d * dist_sma50_pct`
- **Why it works:**
  - **Bullish news + above 50-DMA** = trend-following breakout.
  - **Bullish news + far below 50-DMA** = often gets sold into overhead loss-margin resistance.
  - **Bearish news + extended above 20-DMA** = high-probability mean-reversion / short setup.

---

## 2. Other High-Impact Parameters Not Yet Added

| Priority | Parameter | Why It Helps | Data Source |
| :---: | :--- | :--- | :--- |
| **1** | **NSE Delivery % (`delivery_pct`)** | Distinguishes real institutional accumulation/dumping from intraday retail noise. *(Column already exists in `market_daily`, currently empty.)* | NSE Daily Bhavcopy (`nselib` / NSE archive CSV) |
| **2** | **Sector Relative Strength (`ret_5d - sector_ret_5d`)** | Isolates stock-specific strength vs. whole-sector waves (e.g., IT or PSU Banks moving together). | Computed directly from `daily_features` + `instruments.sector` (zero downloads) |
| **3** | **MA Regime & Volatility Squeeze (`sma20_vs_sma50_pct`, `atr_14_pct`)** | Captures Golden/Death Cross trend state and tight volatility coils before big breakouts. | Computed directly from `market_daily` (zero downloads) |
| **4** | **FII / DII Net Cash Flows** | Tracks whether foreign funds are dumping into domestic buying (macro liquidity regime). | NSE FII/DII daily report |
| **5** | **Pre-Open Gap Filter (`gap_pct > 2.5%`)** | Prevents chasing stocks that already priced in morning news at 9:15 AM. | `intraday_15m` / NSE Pre-Open at 9:12 AM IST |

---

## 3. Recommended Quick Win Next
Features **#1 (News × MA interactions)**, **#2 (Sector Relative Strength)**, and **#3 (MA Regime + ATR)** require **zero external downloads** — we can compute them directly from data already in `market_intel.db` and test if they push 2026 win rate & net return even higher.
