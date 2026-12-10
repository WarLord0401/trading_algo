"""Parallel Track: Freeze V0.9-Full and V0.9-Tech Research Candidates & Shadow Logger.

Strictly freezes V0.9-Full and V0.9-Tech as research candidates (is_approved_v1=False)
with SHA-256 manifests and logs append-only prospective predictions into SQLite and JSONL.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.models.train_hgb import (
    DAILY_FEATURE_COLS,
    DEFAULT_HGB_PARAMS,
    TECH_ONLY_COLS,
    load_audited_daily_dataset,
    make_hgb_classifier,
)

V09_DIR = PROJECT_ROOT / "baselines" / "v0_9"
SHADOW_JSONL_PATH = PROJECT_ROOT / "reports" / "shadow_predictions.jsonl"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ensure_shadow_table(conn) -> None:
    conn.execute(
        """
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
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_shadow_predictions_date_model
            ON shadow_predictions(signal_date, model_version);
        """
    )
    conn.commit()


def freeze_v0_9_candidates(
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = V09_DIR,
) -> dict:
    """Fit and freeze V0.9-Full and V0.9-Tech on audited training data up to train cutoff."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_audited_daily_dataset(db_path)
    train_cutoff = str(df["date"].max())
    freeze_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    specs = [
        ("V0.9-Full", DAILY_FEATURE_COLS, out_dir / "v0_9_full.joblib"),
        ("V0.9-Tech", TECH_ONLY_COLS, out_dir / "v0_9_tech.joblib"),
    ]
    models_meta: dict[str, dict] = {}
    for name, cols, artifact_path in specs:
        clf = make_hgb_classifier()
        clf.fit(df[cols], df["target"])
        classes = [int(c) for c in clf.classes_]
        if classes != [0, 1, 2]:
            raise RuntimeError(f"Unexpected clf.classes_ for {name}: {classes}")

        bundle = {
            "model_version": name,
            "is_approved_v1": False,
            "feature_cols": cols,
            "classes": classes,
            "hgb_params": DEFAULT_HGB_PARAMS,
            "train_cutoff_date": train_cutoff,
            "model": clf,
        }
        joblib.dump(bundle, artifact_path)
        models_meta[name] = {
            "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256_file(artifact_path),
            "feature_cols": cols,
            "n_features": len(cols),
            "classes": classes,
            "class_mapping": {
                "0": "Fall (fwd_ar_5d < -1.5%)",
                "1": "Neutral (-1.5% <= fwd_ar_5d <= +1.5%)",
                "2": "Rise (fwd_ar_5d > +1.5%)",
            },
            "config_sha256": _sha256_json({"feature_cols": cols, "hgb_params": DEFAULT_HGB_PARAMS}),
        }

    manifest = {
        "status": "FROZEN_RESEARCH_CANDIDATE_NOT_V1",
        "is_approved_v1": False,
        "freeze_ts_utc": freeze_ts,
        "train_cutoff_date": train_cutoff,
        "train_rows": int(len(df)),
        "hgb_params": DEFAULT_HGB_PARAMS,
        "models": models_meta,
    }
    manifest_path = out_dir / "v0_9_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _shadow_decision(p_rise: float, p_fall: float, in_portfolio: int) -> str:
    if p_rise >= 0.55:
        return "BUY"
    if in_portfolio == 1 and p_fall >= 0.50:
        return "EXIT_REDUCE"
    return "NO_TRADE"


def log_prospective_shadow_predictions(
    db_path: Path = DEFAULT_DB_PATH,
    manifest_path: Path = V09_DIR / "v0_9_manifest.json",
    jsonl_path: Path = SHADOW_JSONL_PATH,
    after_date: str | None = None,
) -> dict:
    """Append prospective predictions for dates after train_cutoff_date (idempotent)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cutoff_date = after_date or manifest["train_cutoff_date"]
    run_id = f"shadow-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    pred_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = get_connection(db_path)
    try:
        ensure_shadow_table(conn)
        df = pd.read_sql_query(
            """
            SELECT f.*, i.sector
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.date > ? AND f.close > 0
            ORDER BY f.date, f.ticker;
            """,
            conn,
            params=(cutoff_date,),
        )
        if df.empty:
            return {"run_id": run_id, "inserted": 0, "dates": [], "models": list(manifest["models"].keys())}

        df["rvol_20d"] = df["rvol_20d"].clip(lower=0.0, upper=10.0)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        inserted_records = []

        for model_name, meta in manifest["models"].items():
            bundle = joblib.load(PROJECT_ROOT / meta["artifact_path"])
            cols = meta["feature_cols"]
            sub = df.dropna(subset=cols).reset_index(drop=True)
            if sub.empty:
                continue
            probs = bundle["model"].predict_proba(sub[cols])

            for idx, row in sub.iterrows():
                p_fall = float(probs[idx, 0])
                p_neutral = float(probs[idx, 1])
                p_rise = float(probs[idx, 2])
                decision = _shadow_decision(p_rise, p_fall, int(row["in_portfolio"]))
                feat_payload = {c: (None if pd.isna(row[c]) else float(row[c])) for c in cols}
                feat_json = json.dumps(feat_payload, sort_keys=True)
                exec_date = None if pd.isna(row.get("execution_date")) else str(row["execution_date"])
                entry_open = None if pd.isna(row.get("entry_open_t1")) else float(row["entry_open_t1"])
                out_abs = None if pd.isna(row.get("fwd_abs_ret_5d")) else float(row["fwd_abs_ret_5d"])
                out_ar = None if pd.isna(row.get("fwd_ar_5d")) else float(row["fwd_ar_5d"])
                mae = None if pd.isna(row.get("mae_5d")) else float(row["mae_5d"])
                mfe = None if pd.isna(row.get("mfe_5d")) else float(row["mfe_5d"])

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO shadow_predictions (
                        run_id, model_version, model_hash, is_approved_v1,
                        prediction_ts_utc, signal_date, execution_date, ticker,
                        p_fall, p_neutral, p_rise, decision, features_json,
                        entry_open_t1, outcome_abs_ret_5d, outcome_ar_5d, mae_5d, mfe_5d
                    ) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id, model_name, meta["sha256"], pred_ts,
                        str(row["date"]), exec_date, str(row["ticker"]),
                        p_fall, p_neutral, p_rise, decision, feat_json,
                        entry_open, out_abs, out_ar, mae, mfe,
                    ),
                )
                if cur.rowcount == 1:
                    inserted_records.append(
                        {
                            "run_id": run_id,
                            "model_version": model_name,
                            "model_hash": meta["sha256"],
                            "is_approved_v1": False,
                            "prediction_ts_utc": pred_ts,
                            "signal_date": str(row["date"]),
                            "execution_date": exec_date,
                            "ticker": str(row["ticker"]),
                            "p_fall": round(p_fall, 6),
                            "p_neutral": round(p_neutral, 6),
                            "p_rise": round(p_rise, 6),
                            "decision": decision,
                        }
                    )

        conn.commit()
        if inserted_records:
            with jsonl_path.open("a", encoding="utf-8") as f:
                for rec in inserted_records:
                    f.write(json.dumps(rec) + "\n")

        return {
            "run_id": run_id,
            "inserted": len(inserted_records),
            "dates": sorted(df["date"].unique().tolist()),
            "models": list(manifest["models"].keys()),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    m = freeze_v0_9_candidates()
    res = log_prospective_shadow_predictions()
    print(json.dumps({"manifest_cutoff": m["train_cutoff_date"], "train_rows": m["train_rows"], "shadow_log": res}, indent=2))
