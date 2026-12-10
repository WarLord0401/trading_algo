"""Phase 1B: Populate instruments table from official NSE & Nifty 500 CSVs."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db

RAW_DIR = PROJECT_ROOT / "data" / "raw"

EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
FO_MKTLOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def fetch_csv_text(url: str, cache_name: str, timeout: int = 20) -> str:
    """Download a CSV from URL and save a local raw copy for reproducibility."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    raw_path = RAW_DIR / cache_name
    raw_path.write_text(resp.text, encoding="utf-8")
    return resp.text


def parse_fno_symbols(csv_text: str) -> set[str]:
    """Extract stock F&O underlying symbols from NSE fo_mktlots.csv."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        return set()
    # Exclude index derivatives (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50)
    index_symbols = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}
    symbols = {
        str(sym).strip().upper()
        for sym in df["SYMBOL"].dropna()
        if str(sym).strip() and str(sym).strip().upper() not in index_symbols
    }
    return symbols


def parse_nifty500(csv_text: str) -> pd.DataFrame:
    """Parse Nifty 500 constituents CSV with Symbol, Industry, Company Name, ISIN."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df["Industry"] = df["Industry"].astype(str).str.strip()
    df["Company Name"] = df["Company Name"].astype(str).str.strip()
    df["ISIN Code"] = df["ISIN Code"].astype(str).str.strip()
    return df


def parse_equity_l(csv_text: str) -> pd.DataFrame:
    """Parse NSE EQUITY_L.csv keeping standard EQ/BE/SM/BZ series equities."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
    df["NAME OF COMPANY"] = df["NAME OF COMPANY"].astype(str).str.strip()
    df["SERIES"] = df["SERIES"].astype(str).str.strip().str.upper()
    df["ISIN NUMBER"] = df["ISIN NUMBER"].astype(str).str.strip()
    return df


def sync_instruments(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Download NSE Equity, Nifty 500, and F&O lists and upsert into instruments."""
    init_db(db_path)

    eq_text = fetch_csv_text(EQUITY_L_URL, "EQUITY_L.csv")
    n500_text = fetch_csv_text(NIFTY500_URL, "ind_nifty500list.csv")
    fo_text = fetch_csv_text(FO_MKTLOTS_URL, "fo_mktlots.csv")

    eq_df = parse_equity_l(eq_text)
    n500_df = parse_nifty500(n500_text)
    fno_symbols = parse_fno_symbols(fo_text)

    n500_map = n500_df.set_index("Symbol").to_dict(orient="index")

    rows: list[tuple[str, str, str, str, str | None, str, int, int, int]] = []
    seen_tickers: set[str] = set()

    for _, row in eq_df.iterrows():
        ticker = row["SYMBOL"]
        if not ticker or ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)

        n500_info = n500_map.get(ticker)
        is_nifty500 = 1 if n500_info is not None else 0
        is_fno = 1 if ticker in fno_symbols else 0
        # Keep Nifty 500 active by default for 5y OHLCV backfill; others stay ready for portfolio additions.
        is_active = 1 if is_nifty500 == 1 else 0

        rows.append(
            (
                ticker,
                f"{ticker}.NS",
                n500_info["Company Name"] if n500_info else row["NAME OF COMPANY"],
                n500_info["ISIN Code"] if n500_info else row["ISIN NUMBER"],
                n500_info["Industry"] if n500_info else None,
                row["SERIES"],
                is_fno,
                is_nifty500,
                is_active,
            )
        )

    # Ensure any Nifty 500 symbol missing from EQUITY_L (rare edge case) is also included
    for ticker, info in n500_map.items():
        if ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)
        rows.append(
            (
                ticker,
                f"{ticker}.NS",
                info["Company Name"],
                info["ISIN Code"],
                info["Industry"],
                info.get("Series", "EQ"),
                1 if ticker in fno_symbols else 0,
                1,
                1,
            )
        )

    upsert_sql = """
    INSERT INTO instruments (
        ticker, yf_symbol, company_name, isin, sector, series, is_fno, is_nifty500, is_active, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
    ON CONFLICT(ticker) DO UPDATE SET
        yf_symbol = excluded.yf_symbol,
        company_name = excluded.company_name,
        isin = excluded.isin,
        sector = COALESCE(excluded.sector, instruments.sector),
        series = excluded.series,
        is_fno = excluded.is_fno,
        is_nifty500 = excluded.is_nifty500,
        is_active = CASE
            WHEN instruments.ticker IN (SELECT ticker FROM portfolio_holdings) THEN 1
            ELSE excluded.is_active
        END,
        updated_at = datetime('now');
    """

    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, rows)
        total = conn.execute("SELECT COUNT(*) FROM instruments;").fetchone()[0]
        nifty500_cnt = conn.execute("SELECT COUNT(*) FROM instruments WHERE is_nifty500 = 1;").fetchone()[0]
        fno_cnt = conn.execute("SELECT COUNT(*) FROM instruments WHERE is_fno = 1;").fetchone()[0]
        active_cnt = conn.execute("SELECT COUNT(*) FROM instruments WHERE is_active = 1;").fetchone()[0]

    return {
        "total_equities": total,
        "nifty500": nifty500_cnt,
        "fno_eligible": fno_cnt,
        "active_universe": active_cnt,
    }


if __name__ == "__main__":
    stats = sync_instruments()
    print("Instruments sync complete:")
    for key, val in stats.items():
        print(f"  {key}: {val}")
