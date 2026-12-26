# Five-session price direction

Research evaluation of absolute close-to-close price direction. This run is retrospective.

Source data through 2026-12-10. Up means a strictly higher fifth-session close. Down or flat combines the other outcomes.

Latest valid price bars by cohort were equity 2026-12-09, etf 2026-12-10.

**The test did not distinguish the selected model from the historical up-rate.** The model selected on development-year equity Brier score was **hgb**. In the 2026 equity evaluation its Brier gain over the historical up-rate was **+0.000047** (paired 95% date-block interval -0.000546 to +0.000581). Positive gain favors the candidate.

## 2026 retrospective evaluation

| Cohort | Examples | Sessions | Observed up | Historical Brier | Logistic Brier | HGB Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| equity | 110,889 | 225 | 47.25% | 0.249258 | 0.250862 | 0.249211 |
| etf | 654 | 226 | 46.02% | 0.276595 | 0.250155 | 0.248784 |
| GOLDIETF | 226 | 226 | 46.90% | 0.274345 | 0.248657 | 0.248109 |

Lower Brier score is better. ETF and GOLDIETF rows are research diagnostics. The classifiers were trained and calibrated on equities. The rate benchmark uses the calibration window's up-rate for the relevant asset cohort.

## Development evaluation by year

### 2024

| Cohort | Examples | Sessions | Observed up | Historical Brier | Logistic Brier | HGB Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| equity | 100,861 | 241 | 52.28% | 0.252938 | 0.252717 | 0.252358 |
| etf | 168 | 84 | 63.10% | 0.235290 | 0.235109 | 0.235877 |
| GOLDIETF | 84 | 84 | 57.14% | 0.245001 | 0.245490 | 0.245679 |

### 2025

| Cohort | Examples | Sessions | Observed up | Historical Brier | Logistic Brier | HGB Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| equity | 84,311 | 244 | 46.97% | 0.249530 | 0.249827 | 0.249991 |
| etf | 320 | 160 | 62.50% | 0.237881 | 0.250349 | 0.256484 |
| GOLDIETF | 160 | 160 | 68.75% | 0.214855 | 0.253231 | 0.253511 |

## Interpretation

- Current Nifty 500 metadata is a retrospective membership proxy.
- Trading dates require at least one positive-price, positive-volume source bar. A ticker's zero-volume bars do not count as observed prices. Historical first-availability timestamps and price-vendor revisions are unavailable.
- GOLDIETF observations overlap and come from a single instrument. Treat those scores as diagnostic.
- This experiment measures direction probabilities. It does not model fills, costs, expected returns or trading profitability.
- The evaluation-year model files reproduce the fitted candidates for that fold. They are research artifacts. See the manifest for data and dependency fingerprints.
