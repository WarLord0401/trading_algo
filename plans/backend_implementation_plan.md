# Subscriber backend implementation plan

## Status

The local FastAPI MVP has development login, watchlists, holdings, gated briefing and stock routes, a snapshot publisher, and a Razorpay webhook handler. Three integration tests passed against temporary SQLite databases. As of 17 December 2026, the development database has zero published snapshots, job runs, or subscriptions. The repository contains a PostgreSQL migration and example environment settings. Hosted PostgreSQL access, Supabase Auth, subscriber checkout, and the full scheduled publishing flow still need verification. [API](../src/api/main.py) · [Integration tests](../tests/test_api_mvp.py) · [PostgreSQL migration](../src/api/migrations/001_init.sql)

## Beta outcome

An invited user can sign in, save a private watchlist, complete a test subscription, and read the latest published briefing. The API displays the actual market session and its freshness. Subscription expiry removes premium access while the account and watchlist remain available. The hosted API can serve the latest committed briefing while the research PC is offline.

| Component | Role |
| --- | --- |
| Local research SQLite | Raw market inputs, features, research runs and model artifacts used by the existing Python pipeline |
| Scheduled Python worker | Refresh sources, build features, validate coverage, and publish versioned snapshots. Keep model work on the worker. |
| Hosted FastAPI | Serve user and market routes, check ownership and entitlement, and handle signed publishing and billing requests |
| Supabase Auth and PostgreSQL | Manage hosted identities. Persist profiles, user-owned objects, snapshots, billing events, subscriptions and entitlements. |
| Razorpay in test mode | Verify checkout, renewals, failed payments, cancellation and the transition to expired access |

## 1. Finish the local publish flow

Work through the existing publisher and API on the two local SQLite databases. Establish this as the first implementation milestone.

- Give each published dataset an expected NSE session, its actual source session, and coverage before top-N filtering. Track the count of unique instruments with valid traded data and complete features against the intended universe. Configure and document the minimum coverage. Record provenance and publication time separately.
- Mark snapshots stale based on the latest completed session expected from the feed, using the exchange calendar and feed cutoff. A weekend or exchange holiday does not create a new expected session. A partial or failed run records its coverage and reason while the latest complete snapshot stays readable.
- Reuse ingestion and feature building to run a full refresh from a source permitted for local testing. Publish a complete snapshot through the existing internal endpoint. Persist the job result and make retries safe. Keep freshness consistent across health, briefing and stock endpoints.
- Test an old snapshot republished today, a two-instrument partial update, a complete update, a failed worker run and retries. Verify that an entitled test account reads the stored snapshot with the correct market date and freshness. Use fixtures for date-sensitive boundary cases and verify one real local refresh.

**Pass condition** — A complete refresh generates one usable snapshot and one recorded job outcome. Publishing December 9 data on December 17 still yields stale status. A partial update leaves the last complete snapshot available, including when the worker goes offline. [Existing publisher](../src/api/publisher.py) · [API freshness check](../src/api/main.py#L66)

## 2. Verify hosted Postgres and sign-in in staging

- Use the existing migration as the starting point. Apply versioned migrations to a staging Supabase project. Connect FastAPI with a dedicated, least-privileged database role. Keep migrations and service credentials in their deployment roles.
- Use Supabase Auth for hosted identities. Validate the expected issuer, audience and token lifetime, and derive ownership from the verified identity. Keep development authentication local. Staging startup should require explicit configuration and should disable development admin seeding.
- Verify ownership for watchlists and holdings at the API and database boundary. Check grants and row-level policies together. Restrict direct writes to role and entitlement fields. Keep premium snapshots and raw billing events behind backend-only privileges.
- Re-run the local subscriber flow against PostgreSQL, then test two distinct accounts, an expired token, and cross-user access to holdings. Verify a hosted snapshot remains readable with the publisher shut down. Document a backup and restore check for app data.

**Pass condition** — Two staging users sign in through Supabase, see only their own data, and get the correct access decision. SQLite and PostgreSQL both pass the shared API contract tests. [Migration](../src/api/migrations/001_init.sql) · [Authentication entry point](../src/api/auth.py)

## 3. Complete test-mode billing and access

- Create checkout sessions in FastAPI for one configured plan and associate them with the signed-in account. Use Razorpay-hosted checkout and keep provider identifiers and billing status in Postgres.
- Verify webhook signatures against the raw request body. Make event processing and entitlement updates safe to retry, including a crash between receiving an event and applying its effect. Reconcile late or out-of-order events with provider state so an older event cannot overwrite a newer paid-through period.
- Keep billing status separate from entitlement. Check access in the API against the verified coverage period. Define the effective times for cancellations, expiry and payment failures and show the resulting access state through the account endpoint.
- Test one end-to-end checkout, renewal, failed payment, cancellation and expiry. Include duplicate events, reordered events, invalid signatures, and recovery after a failed update.

**Pass condition** — A verified test payment unlocks the briefing, entitlement expiry blocks premium routes, and replaying an earlier event leaves the correct access state. [Existing webhook handler](../src/api/billing.py)

## 4. Run an invite-only beta

- Deploy the API on an always-on Python host and schedule the worker around confirmed source availability. Record the last successful session, coverage, publish lag and billing reconciliation failures. Verify alerting from a failed refresh or billing job.
- Run the sign-in, watchlist, billing and briefing flows with invited testers using test billing and approved data or fixtures.
- Before taking live payments, confirm which data can be displayed or redistributed to subscribers and review the exact paid offering for applicable research and advice requirements. Keep live billing disabled until that review is complete.

**Pass condition** — The deployed beta survives a missed refresh and a failed billing event with correct user access and a visible freshness state. Confirm that the service can be restored from backup.
