"""Local worker script: builds a validated snapshot from SQLite and publishes it to the API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx
import joblib
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "baselines" / "v0_9" / "v0_9_full.joblib"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_snapshot_payload(
    db_path: Path = DEFAULT_DB_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    top_n: int = 100,
) -> dict:
    """Read latest feature date from local SQLite (read-only) and score with frozen model."""
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    feature_cols = bundle.get("feature_cols") or bundle["features"]
    model_version = str(bundle.get("model_version") or model_path.stem)
    model_hash = _sha256_file(model_path)

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        latest_date_row = conn.execute(
            """
            SELECT date AS d
            FROM daily_features
            GROUP BY date
            HAVING COUNT(*) >= 100
            ORDER BY date DESC
            LIMIT 1;
            """
        ).fetchone()
        if not latest_date_row:
            latest_date_row = conn.execute("SELECT MAX(date) AS d FROM daily_features;").fetchone()
        market_date = str(latest_date_row["d"]) if latest_date_row and latest_date_row["d"] else ""
        if not market_date:
            raise RuntimeError("daily_features is empty in local SQLite database")

        latest_market_row = conn.execute("SELECT MAX(date) AS d FROM market_daily;").fetchone()
        latest_news_row = conn.execute("SELECT MAX(published_at) AS ts FROM events_log;").fetchone()

        df = pd.read_sql_query(
            """
            SELECT f.*, i.sector
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.date = ?
            """,
            conn,
            params=(market_date,),
        )
    finally:
        conn.close()

    valid = df.dropna(subset=feature_cols).copy()
    probs = clf.predict_proba(valid[feature_cols]) if not valid.empty else []
    if not valid.empty:
        valid["p_fall"] = probs[:, 0]
        valid["p_neutral"] = probs[:, 1]
        valid["p_rise"] = probs[:, 2]
        valid = valid.sort_values("p_rise", ascending=False).head(top_n)

    items = []
    for _, r in valid.iterrows():
        items.append(
            {
                "ticker": str(r["ticker"]),
                "sector": str(r["sector"] or "-"),
                "is_fno": bool(r["is_fno"]),
                "close": round(float(r["close"]), 2),
                "atr_14_pct": round(float(r["atr_14_pct"]), 3) if pd.notna(r["atr_14_pct"]) else None,
                "rsi_14": round(float(r["rsi_14"]), 2) if pd.notna(r["rsi_14"]) else None,
                "news_score_7d": round(float(r["news_score_7d"]), 3) if pd.notna(r["news_score_7d"]) else 0.0,
                "p_rise": round(float(r["p_rise"]), 4),
                "p_fall": round(float(r["p_fall"]), 4),
            }
        )

    published_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "snapshot_key": f"{market_date}:{model_version}",
        "market_date": market_date,
        "model_version": model_version,
        "model_hash": model_hash,
        "published_at_utc": published_at_utc,
        "freshness_status": "fresh",
        "source_watermarks": {
            "market_daily_max_date": str(latest_market_row["d"]) if latest_market_row else None,
            "daily_features_max_date": market_date,
            "events_log_max_ts": str(latest_news_row["ts"]) if latest_news_row else None,
        },
        "briefing_summary": {
            "universe_scored": int(len(df)),
            "valid_rows": int(len(valid)),
            "top_candidates_published": len(items),
            "india_vix": round(float(valid["india_vix"].iloc[0]), 2) if not valid.empty and pd.notna(valid["india_vix"].iloc[0]) else None,
        },
        "items": items,
    }


def publish_to_api(api_url: str, publisher_key: str, payload: dict) -> dict:
    resp = httpx.post(
        f"{api_url.rstrip('/')}/api/internal/snapshots",
        json=payload,
        headers={"X-Publisher-Key": publisher_key},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish latest SQLite snapshot to subscriber API.")
    parser.add_argument("--api-url", default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--publisher-key", default=os.getenv("PUBLISHER_API_KEY", ""))
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true", help="Print summary instead of POSTing to API.")
    args = parser.parse_args()

    payload = build_snapshot_payload(top_n=args.top_n)
    if args.dry_run:
        summary = {k: v for k, v in payload.items() if k != "items"}
        summary["items_count"] = len(payload["items"])
        summary["top_3"] = payload["items"][:3]
        print(json.dumps(summary, indent=2))
        return

    if not args.publisher_key:
        raise SystemExit("PUBLISHER_API_KEY / --publisher-key is required when not using --dry-run.")
    res = publish_to_api(args.api_url, args.publisher_key, payload)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
