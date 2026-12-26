# Runnable website and app implementation plan

**Status** · Proposed implementation order · 17 December 2026 IST

## First release

Build a responsive website that runs locally with its own FastAPI process and application database. From a clean checkout, a user can start it, sign in, save an NSE stock or ETF, open the instrument, and see example or approved market data with the correct source and session date. The dashboard remains usable through a restart and through outages of optional providers.

Build the watchlist, symbol discovery, stock detail, and basic holdings views first. Show a briefing when a market snapshot has been published. In the initial build, it can summarize observed moves and coverage using deterministic market facts. Account and billing join the staging milestone. Paper-trade and performance pages can follow when their data is ready.

## Architecture decision

Separate the subscriber app and its data from future research execution. Give the browser one app API. The app reads published market data and user state from its own database. The market data path can be populated with fixtures locally and an approved feed in a hosted beta.

```mermaid
flowchart LR
    U["Browser dashboard"] --> A["FastAPI app"]
    A --> D[("Application database")]
    M["Market data importer"] --> A
    R["Future research worker"] -. "Authenticated snapshot publish" .-> A
```

| Component | Initial implementation | Hosted beta |
| --- | --- | --- |
| Frontend | React with TypeScript and Vite in `frontend/`, using the dashboard from the [frontend plan](frontend_ui_ux_plan.md) | Build static assets and serve them on the same origin as `/api`. Route app page reloads to the SPA entry point while keeping API errors as API responses. |
| App API | Extend `src/api/`. Own accounts, watchlists, holdings, entitlements, catalog and published data reads. | Run on an always-on Python host with HTTPS. Use Supabase Auth and the existing staging access plan. |
| App database | Keep the development SQLite app database. Use a fresh temporary database for tests. | Use Supabase PostgreSQL for subscriber and published serving data. Apply versioned migrations and use dedicated credentials. |
| Market importer | Seed a small reproducible sample catalog and price history. Provide a separate import entry point for approved data. | Run independently of browser traffic. Publish price coverage and the last complete session. |
| Research service | An optional integration after the app runs independently | Run on its own deployment and publish versioned research records when a scheduled job finishes. |

Use relative `/api` requests from the browser. In development, use the Vite proxy to route those requests to FastAPI. In a hosted build, the same public origin can serve static assets and forward API paths. [Vite development proxy](https://vite.dev/config/server-options#server-proxy) · [FastAPI static files](https://fastapi.tiangolo.com/tutorial/static-files/)

### Future service integration

Use **scheduled publishing** for the five-session research workflow. A future service can stay available independently and execute its work on the relevant market schedule. It publishes completed results over an authenticated internal API. FastAPI validates them, writes them to the serving database, and returns the latest eligible record on stock pages. This keeps page latency steady and lets the app serve the last published information when a worker is down.

A synchronous app-to-model request fits a future feature that genuinely needs a custom calculation. For that feature, FastAPI can submit a bounded job and return a pending state, then show the result when it arrives. The initial app works with neither execution path configured.

## Data and API contract

The repository already has development auth, watchlists, holdings and briefing routes. The existing snapshot write requires a model version and hash, and stock lookup searches its ranked items. Introduce a market publication contract with its own identity and coverage. Market prices and search results should be available for an eligible instrument independently of ranking. Existing research snapshots can continue to use their own contract. [Current API](../src/api/main.py) · [Repository layer](../src/api/db.py)

| Purpose | App contract |
| --- | --- |
| Sign-in and account | Reuse development register and login and `GET /api/me`. Use local test accounts with explicit development setup. Hosted mode uses managed identity and verified entitlements. |
| Watchlist and holdings | Reuse `/api/watchlists` and `/api/holdings`. Canonicalize tickers, reject unknown symbols using the catalog, enforce ownership, and preserve saved state across browser and API restarts. |
| Search | Add `GET /api/symbols?q=…`. Return canonical symbol, display name, exchange, asset type and configured aliases. |
| Saved stock prices | Add `GET /api/quotes?tickers=…` with a bounded batch size. Return an entry per supported symbol, plus its own price date, currency, source and freshness or unavailable status. |
| Stock pages | Serve an instrument record and latest price from `GET /api/stocks/{ticker}`. Add a date-bounded close history endpoint behind the applicable access rules. A known instrument can open with price unavailable. |
| Briefing and status | Use `GET /api/briefing` for the published market briefing and `/health` for service readiness. Expose market session, publication time, data mode, and coverage in the product status view. Keep API readiness independent of publisher availability. |
| Internal market publish | Accept a versioned payload with snapshot ID or revision, source, market session, publication time, coverage, and typed market records. Validate and commit it atomically. Confirm that replay preserves the same snapshot and that partial updates preserve the last complete briefing. |
| Optional research later | Key records by instrument, model and as-of date. Include target, horizon, source session, model version, publication time and coverage. Render the panel when an eligible record exists. |

Track observed market dates separately from publish time. Treat sample data as an explicit mode with an obvious dashboard label. Block demo seeding and default development admin creation in hosted mode. Keep private holdings and subscriber fields scoped to their owner and enforce the billing gate at the API.

## Implementation milestones

| Phase | Work | Pass condition |
| --- | --- | --- |
| **1. Boot locally** | Add app-only Python dependencies and a frontend lockfile. Build the app shell, local sign-in screen and typed API client. Provide `scripts/run_app.ps1` to start FastAPI and the frontend, with separate commands documented for debugging. Bind development processes to loopback. | From a clean checkout with documented dependencies installed, one command starts the app and exposes its URL. Health and sign-in work with model artifacts and the research database absent. |
| **2. Make the dashboard useful** | Implement catalog search, fixtures, watchlist save and remove, batch quotes, stock detail and close history, then basic holdings. Connect the UI to the real app API. | A test user saves and opens GOLDIETF, sees it after restarting, and can remove it. A known symbol with unavailable price can still be saved and opened. A second account has independent records. |
| **3. Publish real market data** | Add the standalone market importer, market snapshot storage and a briefing assembled from observed data. Validate the session and coverage, keep the last complete snapshot, and log each attempt. Configure an authorized market feed for the intended environment. | Publishing an old session today still shows it as stale. A partial or failed update leaves the prior complete briefing usable. The dashboard stays available while the importer is offline. |
| **4. Stage the subscriber app** | Run the production frontend build and hosted API. Verify PostgreSQL migrations, Supabase Auth, account isolation, and one Razorpay test subscription using the [backend plan](backend_implementation_plan.md). | Two staging accounts can sign in and keep separate watchlists. A verified test payment unlocks the briefing and expiry blocks premium content. Show market freshness after a missed import. |

Add contract tests for market-only publication, missing prices, stale sources, owner isolation and subscription expiry. Add a browser smoke test for sign-in, add stock, stock detail, reload and remove. Check desktop and narrow mobile layouts. The local launch gate uses fixtures with zero network access to the market or research services.

**First implementation slice** — Build the local launcher, dashboard shell, development sign-in and persisted watchlist with the sample catalog and price rows. Use one end-to-end smoke test to prove that slice before adding hosted services.
