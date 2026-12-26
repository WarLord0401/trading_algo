# Five-session price-direction experiment

This experiment estimates the probability that a security's close on the fifth later trading session will exceed its reference close. The two outcomes are **Up** and **Down or flat**. It uses the stored `market_daily.close` field for both prices. The target is price direction, with the source's existing price conventions and no dividend reinvestment calculation. E5 trade execution and the existing V0.9 relative-performance ranker sit outside this experiment.

## Design

- The source SQLite database is opened read-only. Training uses the current Nifty 500 membership flag and available listing history. ETF rows are reserved for separate evaluation, with an additional GOLDIETF breakdown. Current membership is a retrospective proxy.
- Each example uses a completed reference session and price and volume features over windows from 1 through 60 sessions. The 18 features include lagged returns, realized volatility, distance from moving averages, relative volume, and reference-session gap and candle information. The 60-session features require at least 61 closes. Macro and news data are excluded because the existing research features use a next-morning cutoff.
- The shared calendar is the ordered set of dates with positive-price, positive-volume market bars. A ticker missing a traded close on the exact fifth session has no label for the reference date. This preserves the same target session across instruments and excludes zero-volume placeholder bars.
- Logistic regression and histogram gradient boosting use the same equity examples, with hyperparameters fixed in the source or `config.json`. A separate six-month slice calibrates each model. The comparison baseline uses the observed up-rate in that same slice, by instrument cohort.
- Each year has its own chronological fit, calibration and test sets. Outcome dates must precede the next block boundary. Select a candidate on 2024–2025 equity Brier score, then report 2026 separately. The out-of-sample scores come from a historical simulation. The wider project has already inspected 2026 data, so the evaluation is retrospective.
- Compare calibrated probabilities by Brier score, log loss, ROC AUC and reliability bins. The primary 2026 comparison uses a paired ten-session block bootstrap across whole dates to preserve same-day dependence across tickers. Treat the results as probability evaluation.

## Run

From the repository root, using the existing virtual environment on Windows

```powershell
.venv/Scripts/python.exe -m v1.run --run-name reproduce-first-experiment
.venv/Scripts/python.exe -m unittest discover -s v1/tests -v
```

The default input is `data/market_intel.db`. Pass `--db PATH` for a different read-only snapshot and provide a distinct run name for every run. The configuration pins the source end date. Its actual contents and the code and dependency versions are fingerprinted in the manifest.

## Outputs

Every completed run is saved under `v1/runs/<run-name>/`.

| File | Contents |
| --- | --- |
| `report.md` | Evaluation results and interpretation |
| `metrics.json` | Per-fold coverage, probability metrics and calibration bins |
| `predictions.csv.gz` | Historical out-of-sample probabilities, reference and target session dates, and resolved outcomes |
| `models/*.joblib` | Both fitted and calibrated final evaluation-fold research candidates |
| `manifest.json` | Target, configuration, dataset and model fingerprints, fit and calibration ranges, and approval status |

See the [first experiment report](runs/first-experiment/report.md) for the recorded run.
