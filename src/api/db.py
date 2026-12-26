"""Database repository supporting PostgreSQL (Supabase/prod) and SQLite (local dev/tests)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover
    psycopg = None
    dict_row = None


SQLITE_DEV_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT,
    password_hash TEXT,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    notes TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, ticker)
);

CREATE TABLE IF NOT EXISTS holdings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    quantity REAL NOT NULL CHECK (quantity > 0),
    avg_price REAL NOT NULL CHECK (avg_price >= 0),
    platform TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    provider TEXT NOT NULL DEFAULT 'razorpay',
    provider_subscription_id TEXT NOT NULL UNIQUE,
    plan_id TEXT NOT NULL,
    status TEXT NOT NULL,
    current_start TEXT,
    current_end TEXT,
    raw_payload TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entitlements (
    user_id TEXT PRIMARY KEY REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    plan_tier TEXT NOT NULL DEFAULT 'free',
    status TEXT NOT NULL DEFAULT 'inactive',
    active_until TEXT,
    source_subscription_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_events (
    event_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL DEFAULT 'razorpay',
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL,
    received_at TEXT NOT NULL,
    processed_at TEXT
);

CREATE TABLE IF NOT EXISTS published_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_key TEXT NOT NULL UNIQUE,
    market_date TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    published_at_utc TEXT NOT NULL,
    freshness_status TEXT NOT NULL DEFAULT 'fresh',
    source_watermarks TEXT NOT NULL,
    briefing_summary TEXT NOT NULL,
    items TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    finished_at_utc TEXT NOT NULL,
    details TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_json(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (dict, list)):
        return val
    return json.loads(val)


class BackendRepository:
    """Unified DB repository for user isolation, entitlements, webhooks, and snapshots."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.is_sqlite = database_url.startswith("sqlite:///")
        if self.is_sqlite:
            self.sqlite_path = Path(database_url[len("sqlite:///") :])
            if str(self.sqlite_path) != ":memory:":
                self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        elif psycopg is None:
            raise RuntimeError("psycopg is required for PostgreSQL DATABASE_URL")

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        if self.is_sqlite:
            conn = sqlite3.connect(self.sqlite_path)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
            with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
                yield conn
                conn.commit()

    def _ph(self) -> str:
        return "?" if self.is_sqlite else "%s"

    def init_schema(self) -> None:
        if self.is_sqlite:
            with self._conn() as conn:
                conn.executescript(SQLITE_DEV_SCHEMA)
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(user_profiles);").fetchall()}
                if "password_hash" not in cols:
                    conn.execute("ALTER TABLE user_profiles ADD COLUMN password_hash TEXT;")
                if "role" not in cols:
                    conn.execute("ALTER TABLE user_profiles ADD COLUMN role TEXT NOT NULL DEFAULT 'user';")
        else:
            sql_path = Path(__file__).resolve().parent / "migrations" / "001_init.sql"
            with self._conn() as conn:
                conn.execute(sql_path.read_text(encoding="utf-8"))

    def ensure_user(
        self,
        user_id: str,
        email: str,
        full_name: str | None = None,
        password_hash: str | None = None,
        role: str = "user",
    ) -> dict:
        now = _utc_now_iso()
        p = self._ph()
        clean_email = email.strip().lower()
        with self._conn() as conn:
            conn.execute(
                f"""
                INSERT INTO user_profiles (user_id, email, full_name, password_hash, role, created_at, updated_at)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (user_id) DO UPDATE SET
                    email = EXCLUDED.email,
                    updated_at = EXCLUDED.updated_at;
                """,
                (user_id, clean_email, full_name, password_hash, role, now, now),
            )
            conn.execute(
                f"""
                INSERT INTO entitlements (user_id, plan_tier, status, active_until, source_subscription_id, updated_at)
                VALUES ({p}, 'free', 'inactive', NULL, NULL, {p})
                ON CONFLICT (user_id) DO NOTHING;
                """,
                (user_id, now),
            )
            row = conn.execute(
                f"SELECT user_id, email, full_name, role, created_at FROM user_profiles WHERE user_id = {p};",
                (user_id,),
            ).fetchone()
            return dict(row)

    def get_user_by_email(self, email: str) -> dict | None:
        p = self._ph()
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT user_id, email, full_name, password_hash, role, created_at FROM user_profiles WHERE email = {p};",
                (email.strip().lower(),),
            ).fetchone()
            return dict(row) if row else None

    def list_users(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT u.user_id, u.email, u.full_name, u.role, u.created_at,
                       e.plan_tier, e.status AS entitlement_status, e.active_until
                FROM user_profiles u
                LEFT JOIN entitlements e ON e.user_id = u.user_id
                ORDER BY u.created_at DESC;
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_entitlement(self, user_id: str) -> dict | None:
        p = self._ph()
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT user_id, plan_tier, status, active_until, source_subscription_id, updated_at FROM entitlements WHERE user_id = {p};",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_watchlist(self, user_id: str) -> list[dict]:
        p = self._ph()
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT id, user_id, ticker, notes, created_at FROM watchlists WHERE user_id = {p} ORDER BY created_at DESC;",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_watchlist(self, user_id: str, ticker: str, notes: str | None = None) -> dict:
        now = _utc_now_iso()
        t_clean = ticker.strip().upper()
        p = self._ph()
        with self._conn() as conn:
            conn.execute(
                f"""
                INSERT INTO watchlists (user_id, ticker, notes, created_at)
                VALUES ({p}, {p}, {p}, {p})
                ON CONFLICT (user_id, ticker) DO UPDATE SET notes = EXCLUDED.notes;
                """,
                (user_id, t_clean, notes, now),
            )
            row = conn.execute(
                f"SELECT id, user_id, ticker, notes, created_at FROM watchlists WHERE user_id = {p} AND ticker = {p};",
                (user_id, t_clean),
            ).fetchone()
            return dict(row)

    def delete_watchlist(self, user_id: str, ticker: str) -> bool:
        t_clean = ticker.strip().upper()
        p = self._ph()
        with self._conn() as conn:
            cur = conn.execute(
                f"DELETE FROM watchlists WHERE user_id = {p} AND ticker = {p};",
                (user_id, t_clean),
            )
            return cur.rowcount > 0

    def list_holdings(self, user_id: str) -> list[dict]:
        p = self._ph()
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT id, user_id, ticker, quantity, avg_price, platform, created_at, updated_at FROM holdings WHERE user_id = {p} ORDER BY id DESC;",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_holding(
        self,
        user_id: str,
        ticker: str,
        quantity: float,
        avg_price: float,
        platform: str | None = None,
    ) -> dict:
        now = _utc_now_iso()
        t_clean = ticker.strip().upper()
        p = self._ph()
        with self._conn() as conn:
            if self.is_sqlite:
                cur = conn.execute(
                    f"""
                    INSERT INTO holdings (user_id, ticker, quantity, avg_price, platform, created_at, updated_at)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p});
                    """,
                    (user_id, t_clean, quantity, avg_price, platform, now, now),
                )
                row_id = cur.lastrowid
            else:
                row_id = conn.execute(
                    f"""
                    INSERT INTO holdings (user_id, ticker, quantity, avg_price, platform, created_at, updated_at)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}) RETURNING id;
                    """,
                    (user_id, t_clean, quantity, avg_price, platform, now, now),
                ).fetchone()["id"]
            row = conn.execute(
                f"SELECT id, user_id, ticker, quantity, avg_price, platform, created_at, updated_at FROM holdings WHERE id = {p} AND user_id = {p};",
                (row_id, user_id),
            ).fetchone()
            return dict(row)

    def delete_holding(self, user_id: str, holding_id: int) -> bool:
        p = self._ph()
        with self._conn() as conn:
            cur = conn.execute(
                f"DELETE FROM holdings WHERE id = {p} AND user_id = {p};",
                (holding_id, user_id),
            )
            return cur.rowcount > 0

    def record_webhook_event(self, event_id: str, event_type: str, payload: dict) -> bool:
        """Insert webhook event idempotently. Returns False if event_id was already processed."""
        now = _utc_now_iso()
        p = self._ph()
        payload_str = json.dumps(payload)
        with self._conn() as conn:
            existing = conn.execute(
                f"SELECT event_id FROM webhook_events WHERE event_id = {p};",
                (event_id,),
            ).fetchone()
            if existing:
                return False
            conn.execute(
                f"""
                INSERT INTO webhook_events (event_id, provider, event_type, payload, received_at, processed_at)
                VALUES ({p}, 'razorpay', {p}, {p}, {p}, {p});
                """,
                (event_id, event_type, payload_str, now, now),
            )
            return True

    def upsert_subscription_and_entitlement(
        self,
        *,
        user_id: str,
        provider_subscription_id: str,
        plan_id: str,
        sub_status: str,
        current_start: str | None,
        current_end: str | None,
        raw_payload: dict,
        entitlement_status: str,
        plan_tier: str,
        active_until: str | None,
    ) -> None:
        now = _utc_now_iso()
        p = self._ph()
        raw_str = json.dumps(raw_payload)
        with self._conn() as conn:
            conn.execute(
                f"""
                INSERT INTO subscriptions (
                    user_id, provider, provider_subscription_id, plan_id, status,
                    current_start, current_end, raw_payload, updated_at
                )
                VALUES ({p}, 'razorpay', {p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (provider_subscription_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    current_start = EXCLUDED.current_start,
                    current_end = EXCLUDED.current_end,
                    raw_payload = EXCLUDED.raw_payload,
                    updated_at = EXCLUDED.updated_at;
                """,
                (user_id, provider_subscription_id, plan_id, sub_status, current_start, current_end, raw_str, now),
            )
            conn.execute(
                f"""
                INSERT INTO entitlements (user_id, plan_tier, status, active_until, source_subscription_id, updated_at)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (user_id) DO UPDATE SET
                    plan_tier = EXCLUDED.plan_tier,
                    status = EXCLUDED.status,
                    active_until = EXCLUDED.active_until,
                    source_subscription_id = EXCLUDED.source_subscription_id,
                    updated_at = EXCLUDED.updated_at;
                """,
                (user_id, plan_tier, entitlement_status, active_until, provider_subscription_id, now),
            )

    def publish_snapshot(
        self,
        *,
        snapshot_key: str,
        market_date: str,
        model_version: str,
        model_hash: str,
        published_at_utc: str,
        freshness_status: str,
        source_watermarks: dict,
        briefing_summary: dict,
        items: list[dict],
    ) -> dict:
        p = self._ph()
        with self._conn() as conn:
            conn.execute(
                f"""
                INSERT INTO published_snapshots (
                    snapshot_key, market_date, model_version, model_hash,
                    published_at_utc, freshness_status, source_watermarks,
                    briefing_summary, items
                )
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (snapshot_key) DO UPDATE SET
                    published_at_utc = EXCLUDED.published_at_utc,
                    freshness_status = EXCLUDED.freshness_status,
                    source_watermarks = EXCLUDED.source_watermarks,
                    briefing_summary = EXCLUDED.briefing_summary,
                    items = EXCLUDED.items;
                """,
                (
                    snapshot_key,
                    market_date,
                    model_version,
                    model_hash,
                    published_at_utc,
                    freshness_status,
                    json.dumps(source_watermarks),
                    json.dumps(briefing_summary),
                    json.dumps(items),
                ),
            )
            conn.execute(
                f"""
                INSERT INTO job_runs (job_name, status, started_at_utc, finished_at_utc, details)
                VALUES ('publish_snapshot', 'success', {p}, {p}, {p});
                """,
                (published_at_utc, _utc_now_iso(), json.dumps({"snapshot_key": snapshot_key, "items": len(items)})),
            )
        return {"snapshot_key": snapshot_key, "market_date": market_date, "items_count": len(items)}

    def get_latest_snapshot(self) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT snapshot_key, market_date, model_version, model_hash,
                       published_at_utc, freshness_status, source_watermarks,
                       briefing_summary, items
                FROM published_snapshots
                ORDER BY published_at_utc DESC, id DESC
                LIMIT 1;
                """
            ).fetchone()
            if not row:
                return None
            out = dict(row)
            out["market_date"] = str(out["market_date"])
            out["published_at_utc"] = str(out["published_at_utc"])
            out["source_watermarks"] = _parse_json(out["source_watermarks"], {})
            out["briefing_summary"] = _parse_json(out["briefing_summary"], {})
            out["items"] = _parse_json(out["items"], [])
            return out
