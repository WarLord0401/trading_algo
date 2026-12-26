# Product baseline — Indian equity swing trading copilot

**Status:** Draft for review · 11 December 2026 IST

This is the active planning document for the market intelligence and five-session swing research product. Implementation begins after review. The first deployment is a private, local, single-user dashboard with an automated paper-trading ledger.

Use the [runnable app implementation plan](plans/app_implementation_without_model.md) for the next build. It starts with a dashboard and market data that run independently of the model service. The [subscriber backend implementation plan](plans/backend_implementation_plan.md) covers hosted publishing, PostgreSQL, sign-in and billing. The [frontend UI and UX plan](plans/frontend_ui_ux_plan.md) covers the dashboard, navigation and subscriber journeys.

## 1. Product scope

- Rank long swing opportunities across the tracked Nifty 500 universe. Support Nifty 50 and sector filters and a separate holdings view. Expose research coverage when a symbol lacks usable inputs or sits outside the validated universe.
- Let users search NSE symbols and inspect technical signals, relevant headlines, macro context and the frozen model's output. Show what each observation contributes to the research view and how current it is.
- Monitor imported holdings with price, P&L where cost basis is available, evidence of downside risk and portfolio exposure. The holdings view is informational.
- Calculate hypothetical trade setups and whole-share sizing. Keep the editable ₹10,000 calculator default independent of the paper account and its frozen rules.
- Track simulated trade decisions, orders, fills, exits and daily equity. Publish automatic daily briefings, trade updates, and daily, weekly and monthly performance summaries.
- The private release boundary includes swing research, portfolio monitoring and paper trading. Intraday model development and short-selling work are suspended. Additional ensembles and meta-decision models require a separate evaluation of incremental value. Public paid recommendations and broker execution require a separate product decision after forward validation, data-licensing and regulatory review.

## 2. Model and strategy baseline

| Component | Product decision |
| --- | --- |
| Primary model | Use the existing frozen **V0.9-Full** five-session HistGradientBoosting artifact in [the V0.9 manifest](baselines/v0_9/v0_9_manifest.json). It is a research candidate with 30 inputs. |
| Comparison | Run its paired **V0.9-Tech** artifact on the same cutoffs. Show paired coverage and score differences. Compare like-for-like trades only where both models have eligible inputs. |
| Historical evidence | Preserve the [Phase 1 audit](reports/phase_1_audit_report.md), [Phase 1.9 results](reports/phase_1_9_strategy_validation_report.md), [simulator audit](reports/simulator_integrity_report.md), and [Base2025 anchor](baselines/base_2025/base_2025_manifest.json). Verify the Base2025 manifest's zero profit-factor outputs before displaying that metric. |
| E1 research benchmark | Hold through the fifth trading session with the existing E1 time exit alone. |
| E2 research benchmark | Take profit at +5% when fillable, otherwise use the fifth-session time exit, using the existing E2 definition. |
| E5 conservative paper policy | Evaluate long entries from Full, with the historical 0.55 rise-score cutoff as the initial trial proposal. Start with a 1.5× ATR stop clamped to 0.75%–12% and a 3× ATR target clamped to 1.5%–25% of the entry price, a 0.10% equity risk budget and a fifth-session time exit. Publish the exact versioned rules and price assumptions before the first trial session. |
| E0 historical archive | Keep the fixed −2% stop and +5% target in the historical runner, results and audit trail. Treat it as an archived policy in product metadata and omit it from current trade setup and scheduled paper jobs. |

Use the manifest to verify trusted artifact hashes, ordered features, class mapping and training cutoff before loading. Pin the serving environment, preprocessing and sentiment-model revision. An artifact or feature contract mismatch should surface a degraded worker status and prevent a new affected publication. The worker runs frozen inference only.

Label `p_rise` as a five-session rise score for the model's target of outperforming the tracked universe median by more than 1.5 percentage points from T+1 open through T+5 close. Display trade outcomes and hit rates separately. Differences between Full and Tech are model comparisons. For the first release, explain each result from observed indicators, linked news and macro values available at prediction time. Label those observations as context and reserve numerical model attribution for a validated method tied to the same artifact and feature row.

## 3. Architecture

```mermaid
flowchart LR
    S["Scheduler and session calendar"] --> I["Market data ingestion"]
    S --> N["News and macro intelligence"]
    I --> F["Point-in-time features"]
    N --> F
    F --> M["Frozen Full and Tech inference"]
    M --> R["Decision and risk"]
    I --> R
    I --> P
    R --> P["Prospective paper engine"]
    M --> D[("SQLite published snapshots and ledger")]
    P --> D
    D --> A["Read-only API"]
    A --> U["Same-origin web frontend"]
    D --> T["Notification outbox and delivery"]
```

| Module | Responsibility |
| --- | --- |
| 1. Market data ingestion | Collect prices, volumes, symbols, trading sessions, corporate actions and broker or vendor quote evidence when available. Normalize symbol identity. Store source timestamps, local receipt times, revisions and session status. |
| 2. News and macro intelligence | Deduplicate and cluster news, score new headlines, map company and sector links, and store macro observations with source and availability times. Load FinBERT in the worker where needed. |
| 3. Feature engineering | Build immutable feature rows against the exact cutoff, with source lineage and a feature schema version. Keep labels and future outcomes out of the inference input. Reuse the audited temporal alignment with stricter observed availability for forward runs. |
| 4. Frozen ML inference | Score Full and Tech from their pinned feature columns. Record artifact versions and hashes, score/rank, feature reference, run ID and publish time. |
| 5. Decision and risk | Apply the selected paper policy to as-of data. Evaluate eligibility, gap, liquidity, cash, concentration and sizing. Produce explicit skip reasons and a versioned setup template for the UI. |
| 6. Prospective paper engine | Persist eligibility, simulated orders, fills, optional cancellations, positions, fees and marks. Reconcile cash and equity before publishing performance. |
| 7. Read-only API | Serve published snapshots, report data and job status from a read-only database connection. Validate inputs and bound reads. The API process has no training, inference, ingestion, job enqueue or ledger mutation path. |
| 8. Web frontend | Render search, reports and status from API reads. Recompute calculator inputs locally using the worker's published policy parameters and shared calculation fixtures. |
| 9. Notification service | Generate an in-app briefing and trade-update feed from committed data. Persist unique delivery keys and retry state when external channels are enabled. Start Telegram and Discord integration after the dashboard is operational. |

### Jobs, storage and recovery

- Run a single coordinating worker on the local PC with Windows Task Scheduler or an equivalent supervised process. Keep scheduling portable. Use the configured exchange calendar and Asia/Kolkata session times with UTC storage. Poll feeds independently of the browser and record data arrival and job timing.
- Use 08:45 IST as the initial feature cutoff for a regular session, carried over from the existing feature contract. Publish ahead of the configured entry decision deadline. Process an opening gap only with a timely quote and simulate the first eligible fill after the gap decision. Run end-of-day finalization after the source confirms final prices for the relevant session and instrument.
- Reuse the existing SQLite database on a local disk with WAL. Keep ingestion, ledger and notification outbox mutations in the worker process. Publish a coherent snapshot atomically once validated, with the last successful snapshot still readable if a new run fails. Store run and source freshness separately so a stale-but-readable snapshot keeps its original timestamp.
- Proposed data groups are `job_runs` and `source_watermarks`, `feature_snapshots`, `prediction_runs` and `predictions`, `briefings` and `trade_updates`, plus `paper_runs`, `paper_events`, `equity_marks` and `performance_summaries`. Reuse existing instrument, market, news and holdings tables. Keep historical `shadow_predictions` provenance separate from the new trial. Keep read projections rebuildable from committed records.
- Key publication by run type, session, cohort and configuration. Key a decision to its prediction and paper run. Give fills, marks and notifications stable event identities. Use unique constraints and one transaction per logical publish so retries and overlapping invocations leave one result. Restart from durable state and record missed entry windows rather than simulating them after the fact.
- Start bound to loopback with the HTML and API on the same origin. Protect remote use with a named tunnel and an identity allowlist for both UI and API. Verify tunnel authentication before remote requests reach private data. Keep credentials in deployment configuration, outside browser assets and Git. For cloud portability, parameterize paths, ports, secret references and scheduling. Use a persistent local volume for SQLite, with backup and restore verified before depending on remote access.

### Latency and freshness

| Measurement | Proposed acceptance criterion |
| --- | --- |
| Cached reads | Local end-to-end p95 below 1 second for representative ticker lookups and the briefing, including while the worker is publishing. Record API duration and browser time to usable results separately. |
| Fresh single-stock prediction | p95 below 60 seconds from worker start through committed result for healthy upstream requests. Include acquisition, news scoring, feature calculation and inference. Measure warm and cold paths separately. Use a bounded deadline, log timeouts and mark the last result stale or the result unavailable. |
| Freshness | Show observation and publication times, data-source freshness and model version. Set source-specific age limits and required inputs per job. If data are stale or missing, explain which input failed and withhold affected paper entries. |

Measure both flows on the intended PC with representative symbols, a sample that spans sessions, and recorded concurrency, cache state and source failures. Instrument stage timings, error/timeout rates and p50/p95 for each path. A local worker invocation can exercise fresh single-stock inference for diagnosis and timing. Browser search always reads the latest published result.

## 4. UI page plan

| Page | Main content and interactions |
| --- | --- |
| **Briefing** `/` | Session and freshness status, a ranked opportunity summary, market and macro developments, and material portfolio or paper-trade updates. Choose current or archived briefings. |
| **Opportunities** `/opportunities` | Filter by universe, sector, score and supported as-of date. Show rank, Full score, optional Tech score, liquidity and freshness. Link directly to stock analysis. Filter changes have no effect on scheduled strategy rules. |
| **Stock analysis** `/stocks/{ticker}` | Search ticker or company across the app. Show price history, the model snapshot, dated indicator values, linked news with source links and timestamp, relevant macro observations, and a hypothetical setup. Expand comparisons and provenance. |
| **Portfolio** `/portfolio` | Show imported holdings, quantities, exposure by stock and sector, market value, P&L where cost basis is known and supporting risk observations. Display portfolio import age and instrument data age independently. |
| **Paper trades** `/paper-trades` | Show selected run, strategy version, notional paper equity, open and closed positions, simulated fill and exit details, and missed or rejected entries with reasons. Include a timestamped trade update feed. |
| **Performance** `/performance` | Select daily, weekly or monthly views and cohort or benchmark. Show equity curves, realized and unrealized P&L, net return, costs, drawdown and sample size. Clearly label research, replay and prospective views and chart series. |
| **Data and model status** `/status` | Show active artifact and policy versions, last successful jobs, next scheduled run, missing sources and stale-data warnings. |

The stock calculator uses E5 parameters from the published contract, an editable entry price, capital and optional scenario risk input. Show stop, target, whole shares, total cost, planned loss and remaining cash. Use available cash and the risk and exposure limits, including estimated fees and conservative fill costs. Return zero shares with a reason if a single share cannot fit. Calculator scenarios are ephemeral. Show loading, empty, unavailable, degraded and stale states across the dashboard.

## 5. Version 1 API contract

The API uses same-origin `GET` requests under `/api/v1`. JSON resources use numeric INR amounts, ratios in `[0,1]` for model scores, and explicit `_pct` keys for percentage points. Timestamps are ISO 8601 UTC and trading dates are exchange-local `YYYY-MM-DD`. A `snapshot_id` identifies a published bundle and can be passed across related views. Omitted snapshot selectors use the latest committed data. List endpoints use `limit` (default 25, maximum 100) and opaque `cursor` pinned to a snapshot where applicable.

| Route | Query parameters | Response data |
| --- | --- | --- |
| `GET /api/v1/status` | — | Session date and calendar status, `models[]`, `policy`, `sources[]` with freshness, and `jobs[]` with last outcome and next scheduled time. |
| `GET /api/v1/briefing` | `session_date?` | Session date, headline opportunities, dated macro/news summaries, portfolio observations and recent trade updates. |
| `GET /api/v1/opportunities` | `snapshot_id?`, `universe=nifty500\|nifty50`, `sector?`, `min_score?`, `limit?`, `cursor?` | Rows with ticker, name, sector, rank, Full score, optional Tech score, eligibility, reason and data status. Sort by Full score descending with ticker as the tie-breaker. |
| `GET /api/v1/stocks` | `q`, `limit?` | Search results with canonical ticker, name, sector and prediction coverage. |
| `GET /api/v1/stocks/{ticker}` | `snapshot_id?` | Instrument and session metadata, predictions with optional paired comparison, explanation inputs, and E5 setup parameters with price/ATR timestamps. |
| `GET /api/v1/stocks/{ticker}/history` | `from?`, `to?`, `limit?`, `cursor?` | Daily OHLCV and corporate-action/adjustment metadata, with explicit price basis for charts and execution evidence. |
| `GET /api/v1/portfolio` | `snapshot_id?` | Holdings, valuations, exposures, nullable P&L, portfolio import timestamp and position-level data status. |
| `GET /api/v1/paper-trades` | `run_id?`, `status=open\|closed\|skipped\|all`, `from?`, `to?`, `limit?`, `cursor?` | Rows with trade or decision IDs, ticker, model and policy IDs, outcome, quantity, timestamped simulated fills, costs, P&L and skip/exit reason. Dates filter the entry decision session. |
| `GET /api/v1/paper-trades/{id}` | — | Decision provenance and chronological simulated order, fill, mark and exit events. |
| `GET /api/v1/performance` | `cohort=prospective\|research\|replay`, `period=daily\|weekly\|monthly`, `run_id?`, `from?`, `to?` | Period summaries, equity and benchmark series, sample sizes, coverage and accounting status. Default to prospective and daily. |
| `GET /api/v1/updates` | `type=briefing\|trade\|all`, `limit?`, `cursor?` | Timestamped committed briefing and paper-trade events linking back to the source record. |

All successes return `{data, meta}`. `meta` includes `snapshot_id` (nullable for status/search), `as_of`, `freshness` (`fresh`, `stale`, `degraded` or `unavailable`), `warnings[]` with machine-readable codes and messages, and `next_cursor` where applicable. Predictions carry `feature_cutoff_at`, `generated_at`, `published_at`, `market_data_as_of`, `model_version`, `model_sha256`, `horizon_sessions` and `rise_score`, with unavailable scores represented by `null` and a reason. Performance series carry a cohort, date range, model/policy versions, benchmark definition and executed-trade count.

Return `200` with visible freshness warnings for readable stale data. For a recognized instrument outside coverage, return its profile with an unavailable prediction. Use `400` for invalid input, `401`/`403` for authentication/authorization, `404` for unknown resources or explicitly requested snapshots, `405` for mutations, and `503` when a required store/result is unavailable. Errors use `{error:{code,message},meta}`. Scope sensitive portfolio and performance responses to the authenticated user with private no-store headers. Browser requests have no refresh, training, execution or subscription mutation endpoint in this release.

## 6. Prospective validation protocol

1. **Register the trial before the first session.** Write an immutable record of the model and artifact hashes, feature implementation and ordered schema, data sources, universe, cost/slippage estimates, decision deadline, execution policy, risk/position constraints and benchmark definitions. Proposed paper ledger capital is ₹10,00,000 for continuity with Phase 1, separate from the calculator. Any material change starts a newly identified trial cohort.
2. **Prove the event sequence.** Record source observation, local receipt, feature cutoff, prediction generation, publication, decision, earliest eligible execution and simulated fill as separate evidence. Require the prediction to be committed before the execution window, and the entry decision to precede its fill evidence. A late job, reconstructed input, retrospective scoring or unverified timing can be published as replay with a reason. It contributes zero trades to the prospective cohort. All 4,519 existing JSONL records share a 10 December 2026, 16:00:08 IST write timestamp. Preserve [the historical log](reports/shadow_predictions.jsonl) and require independent timely evidence before any legacy row could qualify.
3. **Use achievable paper fills and capital.** Use a quote or eligible subsequent trade/bar observed after the required decision. A gap check that consumes the opening print cannot assume a fill at that same print. Apply a versioned broker and venue cost estimate with slippage and spread assumptions documented to avoid double counting. Limit fills to available cash, whole shares, position and sector caps, and observable liquidity. Avoid future session volume at entry. Log skips, partial fills, missing bars, circuit locks and gaps through stops. If a coarse bar hits both exits, apply the declared conservative ordering only when a fill can be supported. Use unadjusted prices for simulated execution and handle splits/dividends explicitly in the ledger.
4. **Compare on a common basis.** Use the same calendar and eligible inputs for Full vs Tech comparisons and E1/E2 research runs. Compare the primary E5 ledger with cash and a clearly defined Nifty 50 reference, plus a predeclared exposure-aware or matched stock-selection baseline. Keep replay, walk-forward and prospective returns distinct. Describe historical universe membership and reconstructed news limitations when displaying prior reports.
5. **Publish and audit performance.** Mark open positions with the latest eligible price and flag stale marks. Reconcile opening cash, cash movements, fees, holdings value and closing equity to the paise. Show net and gross P&L, open exposure, counts, skips, win rate, drawdown, and Sharpe/profit factor where applicable. Weekly and monthly returns compound from daily equity and use the same trading dates for benchmarks. Report uncertainty and sample size before drawing conclusions. Review after an initial 30–60 trading sessions, then extend if resolved trades are sparse or concentrated. Define the review thresholds before the first evaluated session.

## 7. Target repository structure

Reuse the existing modules when their contracts fit. This is the target layout for the implementation phase.

```text
BASELINE.md                      Active product and implementation plan
plans/
  previous plans/                Archived planning documents and prior baseline
  phase_1*_implementation_log.md Historical implementation evidence
baselines/
  v0_9/                          Frozen Full, Tech and manifest
  base_2025/                     Historical anchor
  v0/                            Original research artifacts
config/
  app.toml                       Local application and scheduler defaults
  strategies/                    Versioned E1, E2 and E5 research/paper settings
data/                            SQLite DB, source files and holdings input
src/
  ingest/                        Market, macro, instrument and portfolio feeds
  intelligence/                  News scoring, deduplication and market context
  pipeline/                      Point-in-time feature building
  models/                        Frozen inference and separate offline research tools
  strategy/                      Decision, risk and sizing rules
  paper/                         Trial, simulated execution and performance ledger
  worker/                        Scheduled jobs, publish coordination and operations CLI
  notifications/                 In-app feed, outbox and future channel adapters
  db/                            Schema, migrations and reader/writer connections
  app/                           Read-only API and same-origin web assets
  backtest/                      Research benchmarking and historical policy runner
  shadow/                        Legacy research logger and provenance tools
reports/                         Existing audits, research results and legacy logs
tests/                           Regression and end-to-end validation
```

## 8. Phased implementation roadmap

| Phase | Deliverables and completion evidence |
| --- | --- |
| **0. Review** | Agree on this plan, the frozen Full/Tech pair, paper capital, eligible universe, trial policy and timing. Confirm a source can support the proposed paper fill assumptions. Inventory current dependencies, artifact hashes, database compatibility and the existing latency baseline. |
| **1. Worker and inference** | Move news ingestion and inference out of `/api/live_refresh`. Schedule point-in-time Full and Tech runs and publish snapshots. Verify parity for versioned features and scores, then exercise late data, stale sources, missed sessions, a worker restart and overlapping runs. |
| **2. Paper engine and first forward session** | Implement durable trial registration, eligibility, E5 sizing, realistic fills, skip logging, equity and comparisons. Reconcile fixtures against the historical simulator where rules match. Test entries on holidays and late data, duplicate events, impossible fills, gaps, circuit locks, ambiguous bars, whole-share sizing and repeated reconciliation. Start forward recording as soon as timing and ledger checks pass. |
| **3. Dashboard and private deployment** | Provide the read-only API, all UI pages, calculator, in-app daily briefings and trade updates, plus local and authenticated tunnel setup. Verify browser requests generate zero writes, API inputs and pagination stay bounded, stale data is visible and both latency targets are measured. Exercise backup and restore and keep the trial running independently of the browser. |
| **4. Forward review and notifications** | Publish daily, weekly and monthly performance and review the planned evidence window as positions resolve. Add Telegram and Discord after the core dashboard is operating. Test duplicate suppression, delivery failure retry, and recovery from an offline worker. |
| **5. Research and portfolio roadmap** | Prioritize historical event analogs, institutional flows and delivery data, regime and macro attribution, and deeper portfolio exposure and risk analytics. Introduce optional context in the UI as evidence is available. Evaluate any new features or model combinations separately before changing an active paper cohort. |

## 9. Prior plan assessment

| Prior document | Disposition and relevant carryover |
| --- | --- |
| [Original MVP plan](plans/previous%20plans/base_plan.md) | Archived. It scheduled long/short entries, fixed E0 exits, intraday expansion and recurring retraining. Retain causal ingestion, daily briefings and a durable paper ledger. |
| [Prior project baseline](plans/previous%20plans/BASELINE.md) | Archived as a dated progress snapshot. It made short/exit and intraday development active and described 2026 as untouched. Use the audits for the later findings on 2026 inspection and historical-universe limits. |
| [Master quantitative roadmap](plans/previous%20plans/master_quant_roadmap.md) | Archived. It coupled paper trading to a new V1 freeze and planned intraday execution. Retain the temporal checks, simulator accounting, matched benchmarks and work on future research modules. |
| [Next quant features](plans/previous%20plans/next_quant_features_plan.md) | Archived. It prioritized new feature tuning on the inspected 2026 window. Retain delivery %, institutional flows and gap evidence in their applicable future or execution work. |
| [Historical context and correlation plan](plans/previous%20plans/historical_context_correlation_plan.md) | Archived. It called for changing feature inputs and retuning before the product baseline. Carry historical analogs, shock backfill and empirical macro correlations into later research. |
| [Phase 1 log](plans/phase_1_implementation_log.md) and [Phase 1.9 log](plans/phase_1_9_implementation_log.md) | Retained as historical implementation evidence. The prospective classification in the Phase 1.9 log is superseded by the timestamp review in Section 6. |
| [V0 snapshot](baselines/v0/BASELINE_v0.md) | Preserved as an artifact of the original research baseline. |
