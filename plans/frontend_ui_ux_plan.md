# Frontend UI and UX plan

**Status** · Design proposal for the subscriber beta · 17 December 2026 IST

Open signed-in users on their own watchlist. The first screen should help them answer three questions quickly. What changed in the stocks I follow? How recent is the information? Where can I inspect the details?

## References and decisions

| Reference | Pattern reviewed | Decision for this product |
| --- | --- | --- |
| [Ghostfolio](https://github.com/ghostfolio/ghostfolio) | Personal portfolio tracking with transactions, accounts and performance views | Give holdings their own Portfolio page. Keep the watchlist lightweight and independent of cost basis or ownership. |
| [InvestingView](https://github.com/RookieMakes/investingview) | One workspace with holdings, scanners, market news and watchlists | Keep Discover and Portfolio a click away from Dashboard. Use a fixed initial layout so people can learn where everything lives. |
| [OpenBB reference backend](https://github.com/OpenBB-finance/backends-for-openbb/tree/main/getting-started/reference-backend) | Tables, charts and narrative widgets with their own data contracts | Give each panel independent loading, freshness and error states. A failed briefing request leaves the watchlist usable. |
| [TradingView Lightweight Charts](https://github.com/tradingview/lightweight-charts) | A financial chart component with interactive time series | Load a simple price chart on the stock detail page when history is available. Consider this library for implementation and follow its attribution guidance if selected. |

Keep the most frequent actions on the dashboard. Use the stock page and disclosure panels for history, definitions, and methodology. Put a material warning beside the number it affects, with source details available on demand. These patterns apply progressive disclosure and the guidance on communicating quality. [NN/G progressive disclosure](https://www.nngroup.com/articles/progressive-disclosure/) · [Office for Statistics Regulation dashboard guidance](https://osr.statisticsauthority.gov.uk/guidance/regulatory-guidance-dashboards/pages/4/) · [Analysis Function dashboard guidance](https://analysisfunction.civilservice.gov.uk/policy-store/data-visualisation-testing-dashboards-for-design-and-accessibility/)

## Navigation and dashboard

| Menu or entry | Page | Main task |
| --- | --- | --- |
| Dashboard | `/dashboard` | Scan saved stocks, add a symbol and see the latest briefing highlight. Default after sign-in. |
| Discover | `/discover` | Search supported NSE instruments and browse published opportunities by sector and universe. |
| Portfolio | `/portfolio` | Record actual holdings and see quantities, cost basis, valuation coverage and exposure. |
| Paper trades | `/paper-trades` | Inspect simulated entries, exits and skipped trades as the paper ledger becomes available. |
| Performance | `/performance` | Review historical research and prospective paper results with explicit cohort, costs, dates and sample size. |
| Account & billing | `/account` | View plan, renewal or expiry and manage access. Place this in the account menu or at the bottom of the sidebar. |
| Stock details | `/stocks/{ticker}` | Reached from search, watchlist, Discover and Portfolio. Show price, chart and dated context. |
| Daily briefing | `/briefing` | Reached from the dashboard. Open the latest complete briefing or a dated briefing when history is available. |
| Data status | `/status` | Reached from freshness messages. Show source coverage, complete market session and last successful publish. |

**Desktop.** Use a compact sidebar, a top search control for company or symbol, and a two-column dashboard. The watchlist takes the wider column. Place the briefing preview in the narrower column. Put the complete market session and any material freshness warning above both panels. Start with a sortable watchlist table showing symbol and company, last available close in INR, one-session change, and the date when it differs from the latest complete session. Use a short selection of facts and one link to the full briefing.

**Mobile.** Search and Add stock stay directly accessible. Use a collapsible menu and stack the watchlist above the briefing. A watchlist row keeps ticker, price, signed change and any missing or stale label visible. Open stock detail as a full page. Preserve the prior list and its scroll position on return. Aim for WCAG 2.2 AA, including visible keyboard focus, text labels for status, support for zoom and reflow, and screen-reader announcements when a save or removal completes. [WCAG 2.2](https://www.w3.org/TR/WCAG22/) · [W3C status messages](https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html)

## Primary journeys

```mermaid
flowchart TD
    A["Sign in"] --> D["Dashboard and personal watchlist"]
    D --> S["Add stock or search company / ticker"]
    S --> W["Choose NSE instrument and save"]
    W --> D
    D --> T["Open stock detail"]
    T --> C["Price, dated context and hypothetical setup"]
    D --> B["Open daily briefing"]
    B --> E{"API confirms briefing entitlement"}
    E -->|Active| F["Read latest complete briefing"]
    E -->|Inactive| P["View plan and start checkout"]
    P --> V["Await verified access"]
    V -->|Access active| F
    V -->|Pending or failed| P
```

1. **First visit.** Open the dashboard after authentication. An empty watchlist has an **Add stock** action. A returning user sees their server-saved symbols straight away. A sign-in link to a protected stock or briefing should return to that app route after sign-in.
2. **Add a stock.** Search by company name, ticker, or supported alias. Show canonical symbol, exchange and instrument type in results. For example, a supported `ICICIGOLD` alias should resolve to `GOLDIETF · NSE · ETF`. Open search with keyboard or tap, let users select the symbol, and expose **Open stock** and **Add to watchlist** where relevant. Mark existing entries as **Saved**. On failure, keep the query and selection so the user can retry. Use the W3C combobox pattern for production autocomplete. [W3C combobox guidance](https://www.w3.org/WAI/ARIA/apg/patterns/combobox/)
3. **Return to a saved stock.** Selecting a row opens its detail page directly. Lead with last close, reference date and a simple close chart. Put sourced news and indicators under **Context**. Put model target and version under **Research** when enabled. Put the existing hypothetical sizing concept under **Trade calculator**, with editable capital and inputs. Save or remove a symbol from either the dashboard or the stock page. Removing a watchlist entry leaves any separately recorded holdings available.
4. **Open a locked briefing.** Keep the dashboard and saved symbols available. Explain what the subscription unlocks, then offer **View plan**. After checkout show **Confirming access** until the app receives verified entitlement. Reopen the intended briefing after confirmation. Offer a retry or account status when payment is pending, failed, or expired.

## Information presentation and sharing

| Information | What the interface shows |
| --- | --- |
| Price | **Last close · 16 Dec · NSE** with currency and a price basis where relevant. Use the timestamp supplied for that instrument. Use **Unavailable** for missing data and **Stale** with the last usable date for old data. |
| Briefing | Distinguish **Market session** from **Published at**. If a refresh is partial or failed, show the last complete session with a concise explanation and a link to status. |
| News and technical context | Show a headline, publisher, date and link to the source. Attribute interpreted context to the relevant observation and indicate how much data is available. |
| Model research | Label V0.9 as **Five-session relative rank**. In its detail view include the benchmark, threshold, model version and inputs as of date. Keep the experimental absolute direction models in internal research while their performance remains preliminary. |
| Paper and historical results | Label each displayed cohort and strategy, and include the period, trade count, benchmark and cost assumptions alongside performance. |
| Links and shared information | Use stable ticker and dated briefing URLs. The API rechecks access when a recipient opens premium material. Keep private watchlists, portfolio values and subscription state out of public previews. |

Use labels and signed changes alongside color, right-align comparable numbers, format INR values for Indian readers and show IST on intraday timestamps. Keep stale and partial markers visible without opening a menu. Offer a text summary beside price charts for keyboard and screen-reader users. [Dashboard metadata guidance](https://analysisfunction.civilservice.gov.uk/policy-store/data-visualisation-testing-dashboards-for-design-and-accessibility/) · [WCAG 2.2](https://www.w3.org/TR/WCAG22/)

## Backend contract for the first frontend build

| UI need | Existing support and next contract |
| --- | --- |
| Session and entitlement | `GET /api/me` already exposes access status. Connect hosted sign-in when staging auth is ready. Preserve the requested route through login and checkout. |
| Save and remove symbols | `GET/POST /api/watchlists` and `DELETE /api/watchlists/{ticker}` already exist. Start with one automatically persisted watchlist per user. |
| Search and watchlist prices | Add an instrument catalog search and a batch lookup for the signed-in user's saved symbols. Return per-symbol dates, source, coverage and availability even when a symbol has no opportunity ranking. Apply the approved market-data and entitlement rules on the server. |
| Stock details | The current `GET /api/stocks/{ticker}` searches the opportunity snapshot. That snapshot contains the top 100 by default. Back stock details with instrument coverage independent of the ranked list and distinguish unknown symbols from recognized symbols with unavailable data. Add dated history before displaying the chart. |
| Briefing and discovery | Reuse `GET /api/briefing` for the latest entitled briefing. Use the backend freshness changes and add explicit price coverage and the eligible universe. Add dedicated opportunity filters when the published dataset supports them. |
| Holdings | The existing holdings endpoints support list, add and remove. Defer aggregate valuations and P&L until the prices and cost basis are available. |
| Billing, paper and performance | Connect hosted checkout after the billing phase. Enable paper trades and performance pages as their data contracts pass the respective backend tests. |

Keep add, remove and entitlement failures distinct from missing market data. A price failure should leave the saved ticker visible and usable. Treat duplicate adds as already saved and restore the prior row state if a removal fails. Use the API as the source of user state so changes persist across devices. [Current API](../src/api/main.py) · [Snapshot publisher](../src/api/publisher.py) · [Backend implementation plan](backend_implementation_plan.md)

## Implementation order and review

1. **Dashboard and watchlist.** Build the responsive shell, Add stock flow, watchlist persistence, empty and error states, and symbol and price coverage. Acceptance requires a new user to save an instrument and find it after signing in again. A symbol outside the ranked set stays available in the watchlist.
2. **Stock detail and briefing.** Connect session-aware freshness, price history and provenance, and the briefing access state. Acceptance requires the user to distinguish a stale price, missing instrument data, and a locked briefing without assistance.
3. **Subscriber flow.** Connect identity, account state, and checkout in staging. Verify that two accounts have independent watchlists and that expired access leaves the watchlist usable. Return users to the briefing once entitlement is confirmed.
4. **Portfolio, paper trades and performance.** Bring these pages online as their data becomes usable. Test desktop and narrow mobile screens, keyboard-only stock search, and five representative tasks with first-time users before broadening the invite list.
