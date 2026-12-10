"""Database connection and schema initialization helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "market_intel.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with WAL mode and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Create tables and indexes from schema.sql if they do not exist."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        cols = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(events_log);").fetchall()
        }
        if cols and "pillar" not in cols:
            conn.execute(
                "ALTER TABLE events_log ADD COLUMN pillar TEXT NOT NULL DEFAULT 'policy_corporate';"
            )
        if cols:
            for ecol, etype in [
                ("available_at_utc", "TEXT"),
                ("event_scope", "TEXT NOT NULL DEFAULT 'macro'"),
                ("event_cluster_id", "INTEGER"),
                ("is_cluster_rep", "INTEGER NOT NULL DEFAULT 1"),
            ]:
                if ecol not in cols:
                    conn.execute(f"ALTER TABLE events_log ADD COLUMN {ecol} {etype};")
        df_cols = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(daily_features);").fetchall()
        }
        if df_cols and "headlines_by_time" not in df_cols:
            conn.execute(
                "ALTER TABLE daily_features ADD COLUMN headlines_by_time TEXT;"
            )
        new_candle_cols = [
            "dist_sma20_pct",
            "dist_sma50_pct",
            "dist_sma200_pct",
            "dist_high_20d_pct",
            "dist_high_252d_pct",
            "upper_wick_pct",
            "lower_wick_pct",
            "body_pct",
            "sma20_vs_sma50_pct",
            "atr_14_pct",
            "sector_rel_ret_5d",
            "news_x_sma20",
            "news_x_sma50",
            "div_adj_flag",
            "entry_open_t1",
            "fwd_abs_ret_5d",
            "fwd_ar_5d",
            "mae_5d",
            "mfe_5d",
        ]
        if df_cols:
            for col in new_candle_cols:
                if col not in df_cols:
                    conn.execute(f"ALTER TABLE daily_features ADD COLUMN {col} REAL;")
            for tcol, ttype in [
                ("feature_cutoff_utc", "TEXT"),
                ("execution_date", "TEXT"),
                ("label_end_date", "TEXT"),
                ("tp_before_sl", "INTEGER"),
            ]:
                if tcol not in df_cols:
                    conn.execute(f"ALTER TABLE daily_features ADD COLUMN {tcol} {ttype};")
        conn.executescript(schema_sql)
    return db_path


def verify_db(db_path: Path = DEFAULT_DB_PATH) -> list[str]:
    """Return sorted table names present in the database."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        ).fetchall()
    return [row["name"] for row in rows]


if __name__ == "__main__":
    created_path = init_db()
    tables = verify_db(created_path)
    print(f"Initialized database at: {created_path}")
    print(f"Tables ({len(tables)}): {', '.join(tables)}")
