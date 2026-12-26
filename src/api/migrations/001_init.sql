-- Subscriber-facing PostgreSQL schema (Supabase-compatible with Row-Level Security).
-- Research/ingestion remains in local SQLite (data/market_intel.db).

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id UUID PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT,
    password_hash TEXT,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS watchlists (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, ticker)
);

CREATE TABLE IF NOT EXISTS holdings (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    quantity NUMERIC(18, 4) NOT NULL CHECK (quantity > 0),
    avg_price NUMERIC(18, 4) NOT NULL CHECK (avg_price >= 0),
    platform TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Billing state (from Razorpay) kept separate from product entitlements.
CREATE TABLE IF NOT EXISTS subscriptions (
    id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    provider TEXT NOT NULL DEFAULT 'razorpay',
    provider_subscription_id TEXT NOT NULL UNIQUE,
    plan_id TEXT NOT NULL,
    status TEXT NOT NULL, -- created, authenticated, active, halted, cancelled, completed
    current_start TIMESTAMPTZ,
    current_end TIMESTAMPTZ,
    raw_payload JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Entitlements control what a user can access and until when.
CREATE TABLE IF NOT EXISTS entitlements (
    user_id UUID PRIMARY KEY REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    plan_tier TEXT NOT NULL DEFAULT 'free', -- free, pro
    status TEXT NOT NULL DEFAULT 'inactive', -- active, inactive, expired
    active_until TIMESTAMPTZ,
    source_subscription_id TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Idempotent webhook event log so duplicate or out-of-order deliveries are safe.
CREATE TABLE IF NOT EXISTS webhook_events (
    event_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL DEFAULT 'razorpay',
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed_at TIMESTAMPTZ
);

-- Published market & model snapshots pushed atomically by the worker.
CREATE TABLE IF NOT EXISTS published_snapshots (
    id BIGSERIAL PRIMARY KEY,
    snapshot_key TEXT NOT NULL UNIQUE, -- e.g. 2026-12-10:v0_9_full
    market_date DATE NOT NULL,
    model_version TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    published_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    freshness_status TEXT NOT NULL DEFAULT 'fresh',
    source_watermarks JSONB NOT NULL DEFAULT '{}'::jsonb,
    briefing_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    items JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_published_snapshots_date
    ON published_snapshots (published_at_utc DESC, market_date DESC);

CREATE TABLE IF NOT EXISTS job_runs (
    id BIGSERIAL PRIMARY KEY,
    job_name TEXT NOT NULL,
    status TEXT NOT NULL, -- success, failed, degraded
    started_at_utc TIMESTAMPTZ NOT NULL,
    finished_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    details JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- Row-Level Security (Supabase Auth uses auth.uid() for direct client access).
ALTER TABLE user_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE watchlists ENABLE ROW LEVEL SECURITY;
ALTER TABLE holdings ENABLE ROW LEVEL SECURITY;
ALTER TABLE subscriptions ENABLE ROW LEVEL SECURITY;
ALTER TABLE entitlements ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS user_profiles_owner ON user_profiles;
CREATE POLICY user_profiles_owner ON user_profiles
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS watchlists_owner ON watchlists;
CREATE POLICY watchlists_owner ON watchlists
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS holdings_owner ON holdings;
CREATE POLICY holdings_owner ON holdings
    FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS subscriptions_owner_read ON subscriptions;
CREATE POLICY subscriptions_owner_read ON subscriptions
    FOR SELECT USING (auth.uid() = user_id);

DROP POLICY IF EXISTS entitlements_owner_read ON entitlements;
CREATE POLICY entitlements_owner_read ON entitlements
    FOR SELECT USING (auth.uid() = user_id);
