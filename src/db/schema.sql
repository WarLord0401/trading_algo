-- Market Intelligence SQLite Schema (Phase 1A)
-- Designed for portfolio-aware shorting (F&O / delivery / exit) and rise-potential discovery.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS instruments (
    ticker TEXT PRIMARY KEY,
    yf_symbol TEXT NOT NULL UNIQUE,
    company_name TEXT,
    isin TEXT,
    sector TEXT,
    series TEXT NOT NULL DEFAULT 'EQ',
    is_fno INTEGER NOT NULL DEFAULT 0 CHECK (is_fno IN (0, 1)),
    is_nifty500 INTEGER NOT NULL DEFAULT 0 CHECK (is_nifty500 IN (0, 1)),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS instrument_lifecycle (
    ticker TEXT PRIMARY KEY,
    isin TEXT,
    company_name TEXT,
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'DELISTED', 'MERGED', 'SUSPENDED', 'ETF')),
    listed_date TEXT,
    delisted_date TEXT,
    delisting_type TEXT,
    prev_ticker TEXT,
    ticker_changed_date TEXT,
    notes TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS universe_membership (
    ticker TEXT NOT NULL,
    index_name TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    effective_until TEXT,
    is_retrospective_proxy INTEGER NOT NULL DEFAULT 1 CHECK (is_retrospective_proxy IN (0, 1)),
    source TEXT NOT NULL,
    notes TEXT,
    PRIMARY KEY (ticker, index_name, effective_from)
);

CREATE TABLE IF NOT EXISTS portfolio_holdings (
    ticker TEXT PRIMARY KEY REFERENCES instruments(ticker) ON DELETE CASCADE,
    qty REAL NOT NULL CHECK (qty > 0),
    avg_buy_price REAL,
    notes TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS market_daily (
    date TEXT NOT NULL,
    ticker TEXT NOT NULL REFERENCES instruments(ticker) ON DELETE CASCADE,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    adj_close REAL,
    volume INTEGER,
    delivery_qty INTEGER,
    delivery_pct REAL,
    PRIMARY KEY (date, ticker)
);

CREATE TABLE IF NOT EXISTS macro_daily (
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    name TEXT,
    close REAL,
    pct_change REAL,
    PRIMARY KEY (date, symbol)
);

CREATE TABLE IF NOT EXISTS entity_exposure (
    ticker TEXT PRIMARY KEY REFERENCES instruments(ticker) ON DELETE CASCADE,
    sector TEXT NOT NULL,
    crude_sensitivity REAL NOT NULL DEFAULT 0.0,
    usd_export_pct REAL NOT NULL DEFAULT 0.0,
    rate_sensitivity REAL NOT NULL DEFAULT 0.0,
    policy_tags TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS events_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    published_at TEXT NOT NULL,
    available_at_utc TEXT,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now')),
    pillar TEXT NOT NULL DEFAULT 'policy_corporate',
    event_scope TEXT NOT NULL DEFAULT 'macro' CHECK (event_scope IN ('direct_corporate', 'sector', 'macro')),
    event_cluster_id INTEGER,
    is_cluster_rep INTEGER NOT NULL DEFAULT 1 CHECK (is_cluster_rep IN (0, 1)),
    source TEXT NOT NULL,
    headline TEXT NOT NULL,
    summary TEXT,
    url TEXT,
    url_hash TEXT NOT NULL UNIQUE,
    tickers_mentioned TEXT,
    raw_tags TEXT
);

CREATE TABLE IF NOT EXISTS intraday_15m (
    timestamp TEXT NOT NULL,
    ticker TEXT NOT NULL REFERENCES instruments(ticker) ON DELETE CASCADE,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume INTEGER,
    PRIMARY KEY (timestamp, ticker)
);

CREATE TABLE IF NOT EXISTS event_stock_links (
    event_id INTEGER NOT NULL REFERENCES events_log(id) ON DELETE CASCADE,
    ticker TEXT NOT NULL REFERENCES instruments(ticker) ON DELETE CASCADE,
    link_type TEXT NOT NULL CHECK (link_type IN ('direct', 'macro_exposure')),
    impact_weight REAL NOT NULL,
    polarity REAL NOT NULL DEFAULT 0.0,
    surprise_score REAL NOT NULL DEFAULT 0.5,
    effective_trade_date TEXT NOT NULL,
    PRIMARY KEY (event_id, ticker)
);

CREATE TABLE IF NOT EXISTS daily_features (
    date TEXT NOT NULL,
    ticker TEXT NOT NULL REFERENCES instruments(ticker) ON DELETE CASCADE,
    close REAL,
    ret_1d REAL,
    ret_5d REAL,
    abnormal_return_1d REAL,
    fwd_ret_5d REAL,
    vol_20d REAL,
    rvol_20d REAL,
    rsi_14 REAL,
    dist_sma20_pct REAL,
    dist_sma50_pct REAL,
    dist_sma200_pct REAL,
    dist_high_20d_pct REAL,
    dist_high_252d_pct REAL,
    upper_wick_pct REAL,
    lower_wick_pct REAL,
    body_pct REAL,
    sma20_vs_sma50_pct REAL,
    atr_14_pct REAL,
    sector_rel_ret_5d REAL,
    news_x_sma20 REAL,
    news_x_sma50 REAL,
    div_adj_flag INTEGER NOT NULL DEFAULT 0,
    nifty_ret_1d REAL,
    india_vix REAL,
    brent_ret_1d REAL,
    usdinr_ret_1d REAL,
    gold_ret_1d REAL,
    news_score_1d REAL NOT NULL DEFAULT 0.0,
    news_score_3d REAL NOT NULL DEFAULT 0.0,
    news_score_7d REAL NOT NULL DEFAULT 0.0,
    news_count_3d INTEGER NOT NULL DEFAULT 0,
    headlines_by_time TEXT,
    feature_cutoff_utc TEXT,
    execution_date TEXT,
    label_end_date TEXT,
    entry_open_t1 REAL,
    fwd_abs_ret_5d REAL,
    fwd_ar_5d REAL,
    mae_5d REAL,
    mfe_5d REAL,
    tp_before_sl INTEGER,
    in_portfolio INTEGER NOT NULL DEFAULT 0 CHECK (in_portfolio IN (0, 1)),
    is_fno INTEGER NOT NULL DEFAULT 0 CHECK (is_fno IN (0, 1)),
    PRIMARY KEY (date, ticker)
);

CREATE TABLE IF NOT EXISTS intraday_15m_features (
    timestamp TEXT NOT NULL,
    date TEXT NOT NULL,
    ticker TEXT NOT NULL REFERENCES instruments(ticker) ON DELETE CASCADE,
    close REAL,
    prev_day_ret REAL,
    prev_day_rsi_14 REAL,
    overnight_gap_pct REAL,
    ret_from_open_pct REAL,
    ret_last_15m REAL,
    ret_last_30m REAL,
    ret_last_60m REAL,
    vwap_dev_pct REAL,
    rvol_15m REAL,
    news_score_this_15m REAL NOT NULL DEFAULT 0.0,
    news_score_prev_15m REAL NOT NULL DEFAULT 0.0,
    news_score_last_60m REAL NOT NULL DEFAULT 0.0,
    news_count_today INTEGER NOT NULL DEFAULT 0,
    has_direct_news INTEGER NOT NULL DEFAULT 0 CHECK (has_direct_news IN (0, 1)),
    headlines_json TEXT,
    fwd_ret_15m REAL,
    fwd_ret_45m REAL,
    in_portfolio INTEGER NOT NULL DEFAULT 0 CHECK (in_portfolio IN (0, 1)),
    is_fno INTEGER NOT NULL DEFAULT 0 CHECK (is_fno IN (0, 1)),
    PRIMARY KEY (timestamp, ticker)
);

CREATE INDEX IF NOT EXISTS idx_market_daily_ticker_date
    ON market_daily(ticker, date);

CREATE INDEX IF NOT EXISTS idx_macro_daily_symbol_date
    ON macro_daily(symbol, date);

CREATE INDEX IF NOT EXISTS idx_events_log_published
    ON events_log(published_at);

CREATE INDEX IF NOT EXISTS idx_events_log_pillar
    ON events_log(pillar, published_at);

CREATE INDEX IF NOT EXISTS idx_intraday_15m_ticker_ts
    ON intraday_15m(ticker, timestamp);

CREATE INDEX IF NOT EXISTS idx_event_stock_links_ticker_date
    ON event_stock_links(ticker, effective_trade_date);

CREATE INDEX IF NOT EXISTS idx_daily_features_ticker_date
    ON daily_features(ticker, date);

CREATE INDEX IF NOT EXISTS idx_intraday_15m_features_ticker_ts
    ON intraday_15m_features(ticker, timestamp);

CREATE INDEX IF NOT EXISTS idx_instruments_fno
    ON instruments(is_fno);

CREATE TABLE IF NOT EXISTS shadow_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    is_approved_v1 INTEGER NOT NULL DEFAULT 0 CHECK (is_approved_v1 IN (0, 1)),
    prediction_ts_utc TEXT NOT NULL,
    signal_date TEXT NOT NULL,
    execution_date TEXT,
    ticker TEXT NOT NULL,
    p_fall REAL NOT NULL,
    p_neutral REAL NOT NULL,
    p_rise REAL NOT NULL,
    decision TEXT NOT NULL,
    features_json TEXT NOT NULL,
    entry_open_t1 REAL,
    outcome_abs_ret_5d REAL,
    outcome_ar_5d REAL,
    mae_5d REAL,
    mfe_5d REAL,
    UNIQUE(model_version, signal_date, ticker)
);

CREATE INDEX IF NOT EXISTS idx_shadow_predictions_date_model
    ON shadow_predictions(signal_date, model_version);
