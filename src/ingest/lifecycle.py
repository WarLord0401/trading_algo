"""Sub-Phase 1.2: Instrument lifecycle & honest point-in-time universe membership tracking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db

RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _parse_nse_date(val: object) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    for fmt in ("%d-%b-%Y", "%d-%b-%y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def sync_lifecycle_and_universe(db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Populate instrument_lifecycle and universe_membership from official NSE CSVs."""
    init_db(db_path)

    eq_df = pd.read_csv(RAW_DIR / "EQUITY_L.csv")
    eq_df.columns = [c.strip() for c in eq_df.columns]

    sym_df = pd.read_csv(RAW_DIR / "symbolchange.csv")
    sym_df.columns = [c.strip() for c in sym_df.columns]

    del_df = pd.read_csv(RAW_DIR / "delisted.csv")
    del_df.columns = [c.strip() for c in del_df.columns]

    # Map NEW SYMBOL -> latest (OLD SYMBOL, EFFECTIVE DATE)
    sym_changes: dict[str, tuple[str, str | None]] = {}
    for _, r in sym_df.iterrows():
        old_s = str(r.get("OLD SYMBOL", "")).strip().upper()
        new_s = str(r.get("NEW SYMBOL", "")).strip().upper()
        eff_d = _parse_nse_date(r.get("EFFECTIVE DATE"))
        if new_s and old_s and new_s != "NAN":
            sym_changes[new_s] = (old_s, eff_d)

    lifecycle_rows: list[tuple] = []
    seen: set[str] = set()
    listed_dates: dict[str, str] = {}

    # 1. Active listed equities from EQUITY_L.csv
    for _, r in eq_df.iterrows():
        ticker = str(r.get("SYMBOL", "")).strip().upper()
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        listed_d = _parse_nse_date(r.get("DATE OF LISTING"))
        if listed_d:
            listed_dates[ticker] = listed_d
        prev_t, chg_d = sym_changes.get(ticker, (None, None))
        lifecycle_rows.append(
            (
                ticker,
                str(r.get("ISIN NUMBER", "")).strip(),
                str(r.get("NAME OF COMPANY", "")).strip(),
                "ACTIVE",
                listed_d,
                None,
                None,
                prev_t,
                chg_d,
                "NSE EQUITY_L.csv" + (f" | Prev symbol: {prev_t}" if prev_t else ""),
            )
        )

    # 2. Delisted equities from delisted.csv
    delisted_count = 0
    for _, r in del_df.iterrows():
        ticker = str(r.get("Symbol", "")).strip().upper()
        if not ticker or ticker == "NAN" or ticker in seen:
            continue
        seen.add(ticker)
        del_d = _parse_nse_date(r.get("Delisted Date"))
        del_type = str(r.get("Type of Delisting", "")).strip()
        prev_t, chg_d = sym_changes.get(ticker, (None, None))
        lifecycle_rows.append(
            (
                ticker,
                None,
                str(r.get("Company", "")).strip(),
                "DELISTED",
                None,
                del_d,
                del_type,
                prev_t,
                chg_d,
                "NSE delisted.csv (historical price series not present in Yahoo active universe)",
            )
        )
        delisted_count += 1

    # 3. Any portfolio ETFs or remaining instruments not in EQUITY_L
    with get_connection(db_path) as conn:
        inst_rows = conn.execute(
            "SELECT ticker, isin, company_name, series, is_nifty500 FROM instruments;"
        ).fetchall()

    nifty500_tickers = [r["ticker"] for r in inst_rows if r["is_nifty500"] == 1]
    for r in inst_rows:
        t = r["ticker"]
        if t not in seen:
            seen.add(t)
            status = "ETF" if r["series"] == "ETF" else "ACTIVE"
            lifecycle_rows.append(
                (t, r["isin"], r["company_name"], status, None, None, None, None, None, "instruments table")
            )

    # Build honest universe_membership records for Nifty 500 (bounded by actual listing date, flagged as retrospective proxy)
    membership_rows: list[tuple] = []
    post_2021_listings = 0
    for t in nifty500_tickers:
        ld = listed_dates.get(t)
        eff_from = ld if (ld and ld > "2021-12-09") else "2021-12-09"
        if ld and ld > "2021-12-09":
            post_2021_listings += 1
        membership_rows.append(
            (
                t,
                "NIFTY500",
                eff_from,
                None,
                1,
                "ind_nifty500list.csv + EQUITY_L.csv",
                "Current-universe retrospective proxy: true historical index add/drop dates unavailable; bounded by NSE listing date.",
            )
        )

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO instrument_lifecycle (
                ticker, isin, company_name, status, listed_date, delisted_date,
                delisting_type, prev_ticker, ticker_changed_date, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(ticker) DO UPDATE SET
                status = excluded.status,
                listed_date = COALESCE(excluded.listed_date, instrument_lifecycle.listed_date),
                delisted_date = COALESCE(excluded.delisted_date, instrument_lifecycle.delisted_date),
                delisting_type = COALESCE(excluded.delisting_type, instrument_lifecycle.delisting_type),
                prev_ticker = COALESCE(excluded.prev_ticker, instrument_lifecycle.prev_ticker),
                ticker_changed_date = COALESCE(excluded.ticker_changed_date, instrument_lifecycle.ticker_changed_date),
                notes = excluded.notes,
                updated_at = datetime('now');
            """,
            lifecycle_rows,
        )
        conn.executemany(
            """
            INSERT INTO universe_membership (
                ticker, index_name, effective_from, effective_until, is_retrospective_proxy, source, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, index_name, effective_from) DO UPDATE SET
                effective_until = excluded.effective_until,
                is_retrospective_proxy = excluded.is_retrospective_proxy,
                source = excluded.source,
                notes = excluded.notes;
            """,
            membership_rows,
        )

        # Audit: check if any market_daily row precedes official NSE listed_date
        pre_listing_rows = conn.execute(
            """
            SELECT COUNT(*) FROM market_daily m
            JOIN instrument_lifecycle l ON l.ticker = m.ticker
            WHERE l.listed_date IS NOT NULL AND m.date < l.listed_date;
            """
        ).fetchone()[0]

        n500_symbol_changes = conn.execute(
            """
            SELECT COUNT(*) FROM instrument_lifecycle l
            JOIN instruments i ON i.ticker = l.ticker
            WHERE i.is_nifty500 = 1 AND l.prev_ticker IS NOT NULL;
            """
        ).fetchone()[0]

    return {
        "lifecycle_total": len(lifecycle_rows),
        "delisted_cataloged": delisted_count,
        "nifty500_membership_rows": len(membership_rows),
        "nifty500_listed_after_2021_12_09": post_2021_listings,
        "nifty500_with_symbol_changes": n500_symbol_changes,
        "market_daily_pre_listing_anomalies": pre_listing_rows,
    }


if __name__ == "__main__":
    stats = sync_lifecycle_and_universe()
    print("Sub-Phase 1.2 Lifecycle & Universe Audit:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
