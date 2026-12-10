"""Phase 1D: Generate and load entity_exposure.csv for Nifty 500 (and portfolio) stocks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db

EXPOSURE_CSV_PATH = PROJECT_ROOT / "data" / "entity_exposure.csv"

# Baseline macro sensitivities by NSE Industry classification:
# (crude_sensitivity [-1..1], usd_export_pct [0..100], rate_sensitivity [-1..1], default_tags)
SECTOR_DEFAULTS: dict[str, tuple[float, float, float, list[str]]] = {
    "Information Technology": (0.0, 75.0, -0.2, ["IT", "US_Exports"]),
    "Financial Services": (-0.1, 0.0, -0.7, ["Banking_Finance", "RBI_Rates"]),
    "Oil Gas & Consumable Fuels": (0.4, 10.0, -0.2, ["Energy", "Crude"]),
    "Automobile and Auto Components": (-0.4, 15.0, -0.5, ["Auto", "EV_Transition"]),
    "Chemicals": (-0.6, 35.0, -0.2, ["Chemicals", "Crude_Input"]),
    "Fast Moving Consumer Goods": (-0.3, 5.0, -0.2, ["FMCG", "Rural_Demand"]),
    "Healthcare": (0.0, 45.0, -0.1, ["Pharma", "USFDA"]),
    "Capital Goods": (-0.1, 15.0, -0.4, ["Capex", "Infra"]),
    "Metals & Mining": (0.2, 20.0, -0.3, ["Metals", "China_Demand"]),
    "Power": (-0.2, 0.0, -0.5, ["Power", "Energy_Transition"]),
    "Consumer Durables": (-0.2, 5.0, -0.4, ["Consumer_Durables"]),
    "Consumer Services": (-0.2, 5.0, -0.3, ["Consumer_Services"]),
    "Realty": (-0.1, 0.0, -0.8, ["Real_Estate", "RBI_Rates"]),
    "Construction": (-0.2, 5.0, -0.5, ["Infra", "Govt_Capex"]),
    "Construction Materials": (-0.4, 5.0, -0.4, ["Cement_Materials", "Infra"]),
    "Telecommunication": (0.0, 5.0, -0.5, ["Telecom", "Tariff"]),
    "Services": (-0.3, 10.0, -0.3, ["Services"]),
    "Textiles": (-0.2, 45.0, -0.3, ["Textiles", "Exports"]),
    "Media Entertainment & Publication": (0.0, 5.0, -0.2, ["Media"]),
    "Diversified": (-0.1, 10.0, -0.3, ["Diversified"]),
}

# High-precision overrides for key macro/policy-sensitive stocks
TICKER_OVERRIDES: dict[str, tuple[float | None, float | None, float | None, list[str]]] = {
    # Upstream Oil (bullish crude) vs OMCs / Aviation / Paints / Tyres (bearish crude)
    "ONGC": (0.85, 10.0, -0.1, ["Upstream_Oil", "Crude"]),
    "OIL": (0.85, 5.0, -0.1, ["Upstream_Oil", "Crude"]),
    "RELIANCE": (0.45, 25.0, -0.2, ["Refining", "Telecom", "Retail"]),
    "IOC": (-0.65, 5.0, -0.3, ["OMC", "Crude"]),
    "BPCL": (-0.65, 5.0, -0.3, ["OMC", "Crude"]),
    "HINDPETRO": (-0.70, 5.0, -0.3, ["OMC", "Crude"]),
    "INDIGO": (-0.85, 15.0, -0.4, ["Aviation", "ATF_Crude"]),
    "ASIANPAINT": (-0.75, 5.0, -0.2, ["Paints", "Crude_Input"]),
    "BERGEPAINT": (-0.75, 5.0, -0.2, ["Paints", "Crude_Input"]),
    "KANSAINER": (-0.70, 5.0, -0.2, ["Paints", "Crude_Input"]),
    "PIDILITIND": (-0.65, 5.0, -0.2, ["Chemicals", "Crude_Input"]),
    "MRF": (-0.60, 10.0, -0.3, ["Tyres", "Crude_Input"]),
    "APOLLOTYRE": (-0.60, 20.0, -0.3, ["Tyres", "Crude_Input"]),
    "CEATLTD": (-0.60, 15.0, -0.3, ["Tyres", "Crude_Input"]),
    "BALKRISIND": (-0.50, 70.0, -0.2, ["Tyres", "Exports"]),
    # Defense & Make in India
    "HAL": (0.0, 5.0, 0.0, ["Defense", "MakeInIndia", "PSU"]),
    "BEL": (0.0, 5.0, 0.0, ["Defense", "Electronics", "PSU"]),
    "MAZDOCK": (0.0, 5.0, 0.0, ["Defense", "Shipbuilding", "PSU"]),
    "COCHINSHIP": (0.0, 10.0, 0.0, ["Defense", "Shipbuilding", "PSU"]),
    "GRSE": (0.0, 5.0, 0.0, ["Defense", "Shipbuilding", "PSU"]),
    "BDL": (0.0, 5.0, 0.0, ["Defense", "Missiles", "PSU"]),
    "DATAPATTNS": (0.0, 5.0, -0.1, ["Defense", "Electronics"]),
    "SOLARINDS": (-0.1, 25.0, -0.2, ["Defense", "Explosives"]),
    # Electronics / PLI
    "DIXON": (-0.1, 10.0, -0.3, ["PLI", "Electronics", "EMS"]),
    "KAYNES": (-0.1, 15.0, -0.3, ["PLI", "Electronics", "EMS"]),
    "SYRMA": (-0.1, 20.0, -0.3, ["PLI", "Electronics", "EMS"]),
    "AMBER": (-0.1, 5.0, -0.3, ["PLI", "Electronics", "Consumer_Durables"]),
    "PGEL": (-0.1, 5.0, -0.3, ["PLI", "Electronics"]),
    # Gold / Jewellery
    "TITAN": (0.0, 5.0, -0.2, ["Gold", "Jewellery", "Consumer"]),
    "KALYANKJIL": (0.0, 15.0, -0.3, ["Gold", "Jewellery", "Consumer"]),
    # Major US-export IT
    "TCS": (0.0, 82.0, -0.2, ["IT", "US_Exports", "AI"]),
    "INFY": (0.0, 85.0, -0.2, ["IT", "US_Exports", "AI"]),
    "WIPRO": (0.0, 80.0, -0.2, ["IT", "US_Exports"]),
    "HCLTECH": (0.0, 82.0, -0.2, ["IT", "US_Exports"]),
    "TECHM": (0.0, 75.0, -0.2, ["IT", "US_Exports"]),
    "LTIM": (0.0, 85.0, -0.2, ["IT", "US_Exports"]),
    "PERSISTENT": (0.0, 88.0, -0.2, ["IT", "US_Exports"]),
    "COFORGE": (0.0, 80.0, -0.2, ["IT", "US_Exports"]),
}


def generate_exposure_csv(
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Path = EXPOSURE_CSV_PATH,
) -> int:
    """Generate data/entity_exposure.csv for all active instruments if not already customized."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT ticker, sector FROM instruments WHERE is_active = 1 ORDER BY ticker;"
        ).fetchall()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "ticker",
                "sector",
                "crude_sensitivity",
                "usd_export_pct",
                "rate_sensitivity",
                "policy_tags",
            ]
        )
        for r in rows:
            ticker = r["ticker"]
            sector = r["sector"] or "Diversified"
            crude, usd_pct, rate, tags = SECTOR_DEFAULTS.get(
                sector, (0.0, 10.0, -0.2, [sector.replace(" ", "_")])
            )
            if ticker in TICKER_OVERRIDES:
                ov_crude, ov_usd, ov_rate, ov_tags = TICKER_OVERRIDES[ticker]
                crude = crude if ov_crude is None else ov_crude
                usd_pct = usd_pct if ov_usd is None else ov_usd
                rate = rate if ov_rate is None else ov_rate
                tags = ov_tags

            writer.writerow(
                [ticker, sector, crude, usd_pct, rate, json.dumps(tags)]
            )
    return len(rows)


def load_exposure_from_csv(
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Path = EXPOSURE_CSV_PATH,
) -> int:
    """Upsert entity_exposure table from data/entity_exposure.csv."""
    init_db(db_path)
    records: list[tuple[str, str, float, float, float, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                (
                    row["ticker"].strip().upper(),
                    row["sector"].strip(),
                    float(row["crude_sensitivity"]),
                    float(row["usd_export_pct"]),
                    float(row["rate_sensitivity"]),
                    row["policy_tags"].strip(),
                )
            )

    upsert_sql = """
    INSERT INTO entity_exposure (
        ticker, sector, crude_sensitivity, usd_export_pct, rate_sensitivity, policy_tags, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
    ON CONFLICT(ticker) DO UPDATE SET
        sector = excluded.sector,
        crude_sensitivity = excluded.crude_sensitivity,
        usd_export_pct = excluded.usd_export_pct,
        rate_sensitivity = excluded.rate_sensitivity,
        policy_tags = excluded.policy_tags,
        updated_at = datetime('now');
    """
    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, records)
        count = conn.execute("SELECT COUNT(*) FROM entity_exposure;").fetchone()[0]
    return count


if __name__ == "__main__":
    generated = generate_exposure_csv()
    loaded = load_exposure_from_csv()
    print(f"Generated {generated} rows in {EXPOSURE_CSV_PATH}")
    print(f"Loaded {loaded} rows into entity_exposure")
