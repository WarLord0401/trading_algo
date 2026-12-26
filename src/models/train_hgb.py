"""Sub-Phase 1.3 / 1.7: Purged Chronological Walk-Forward HistGradientBoosting Trainer.

Replaces the misleadingly named train_lgbm.py (with compatibility wrapper preserved)
and trains on purged splits using T+1 Open -> T+5 Close targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.pipeline.temporal import purge_walk_forward_train

MODELS_DIR = PROJECT_ROOT / "models"

DAILY_FEATURE_COLS = [
    "ret_1d", "ret_5d", "abnormal_return_1d", "vol_20d", "rvol_20d", "rsi_14",
    "dist_sma20_pct", "dist_sma50_pct", "dist_sma200_pct",
    "dist_high_20d_pct", "dist_high_252d_pct",
    "upper_wick_pct", "lower_wick_pct", "body_pct",
    "sma20_vs_sma50_pct", "atr_14_pct", "sector_rel_ret_5d",
    "news_x_sma20", "news_x_sma50", "div_adj_flag",
    "nifty_ret_1d", "india_vix", "brent_ret_1d", "usdinr_ret_1d", "gold_ret_1d",
    "news_score_1d", "news_score_3d", "news_score_7d", "news_count_3d", "is_fno",
]

TECH_ONLY_COLS = [
    "ret_1d", "ret_5d", "abnormal_return_1d", "vol_20d", "rvol_20d", "rsi_14",
    "dist_sma20_pct", "dist_sma50_pct", "dist_sma200_pct",
    "dist_high_20d_pct", "dist_high_252d_pct",
    "upper_wick_pct", "lower_wick_pct", "body_pct",
    "sma20_vs_sma50_pct", "atr_14_pct", "sector_rel_ret_5d", "div_adj_flag", "is_fno",
]

NEWS_ONLY_COLS = [
    "news_score_1d", "news_score_3d", "news_score_7d", "news_count_3d",
    "news_x_sma20", "news_x_sma50",
]

DEFAULT_HGB_PARAMS = {
    "max_iter": 400,
    "learning_rate": 0.03,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 300,
    "l2_regularization": 10.0,
}


def make_hgb_classifier(params: dict | None = None) -> HistGradientBoostingClassifier:
    cfg = {**DEFAULT_HGB_PARAMS, **(params or {})}
    return HistGradientBoostingClassifier(random_state=42, **cfg)


def load_audited_daily_dataset(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load daily_features with T+1 Open -> T+5 Close targets and outlier clipping."""
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT f.*, i.sector
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.fwd_abs_ret_5d IS NOT NULL
              AND f.fwd_ar_5d IS NOT NULL
              AND f.entry_open_t1 > 0
              AND f.close > 0
            ORDER BY f.date, f.ticker;
            """,
            conn,
        )

    df["rvol_20d"] = df["rvol_20d"].clip(lower=0.0, upper=10.0)
    for col in ["ret_1d", "ret_5d", "abnormal_return_1d", "fwd_abs_ret_5d", "fwd_ar_5d"]:
        lo, hi = df[col].quantile([0.005, 0.995])
        df[col] = df[col].clip(lower=lo, upper=hi)

    df = df.dropna(subset=DAILY_FEATURE_COLS + ["fwd_abs_ret_5d", "fwd_ar_5d", "label_end_date"]).reset_index(drop=True)
    # 3-class target on T+1 Open -> T+5 Close abnormal return
    df["target"] = np.where(df["fwd_ar_5d"] > 1.5, 2, np.where(df["fwd_ar_5d"] < -1.5, 0, 1))
    df["year"] = df["date"].str[:4].astype(int)
    return df


def run_purged_walk_forward_predictions(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "target",
    folds: tuple[tuple[str, str, str], ...] = (
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", "2026-12-31"),
    ),
) -> pd.DataFrame:
    """Generate out-of-sample predictions across purged chronological walk-forward folds."""
    oos_frames = []
    for _yr, val_start, val_end in folds:
        raw_train = df["date"] < val_start
        purged_train = purge_walk_forward_train(df, raw_train, val_start_date=val_start)
        test_mask = (df["date"] >= val_start) & (df["date"] <= val_end)
        if purged_train.sum() < 500 or test_mask.sum() < 100:
            continue

        # Assert strict purging invariant: zero overlap with validation start
        assert df.loc[purged_train, "label_end_date"].max() < val_start

        clf = make_hgb_classifier()
        clf.fit(df.loc[purged_train, feature_cols], df.loc[purged_train, target_col])
        probs = clf.predict_proba(df.loc[test_mask, feature_cols])

        fold_df = df.loc[
            test_mask,
            [
                "date", "execution_date", "label_end_date", "ticker", "sector",
                "close", "entry_open_t1", "fwd_abs_ret_5d", "fwd_ar_5d",
                "mae_5d", "mfe_5d", "tp_before_sl", "in_portfolio", "is_fno",
                "india_vix", "dist_sma50_pct",
            ],
        ].copy()
        fold_df["p_fall"] = probs[:, 0]
        fold_df["p_neutral"] = probs[:, 1]
        fold_df["p_rise"] = probs[:, 2]
        fold_df["purged_train_rows"] = int(purged_train.sum())
        fold_df["purged_dropped_rows"] = int(raw_train.sum() - purged_train.sum())
        oos_frames.append(fold_df)

    return pd.concat(oos_frames, ignore_index=True) if oos_frames else pd.DataFrame()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_purged_model_pair(
    cutoff_date: str | None = None,
    out_dir: Path | None = None,
    prefix: str = "model",
    is_approved_v1: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict:
    """Train and freeze Full (30-feature) and Tech-Only (19-feature) models with strict label purging."""
    df = load_audited_daily_dataset(db_path)
    if cutoff_date:
        train_df = df[df["label_end_date"] <= cutoff_date].copy()
        effective_cutoff = cutoff_date
    else:
        train_df = df
        effective_cutoff = str(df["date"].max())

    if train_df.empty:
        raise ValueError(f"No training rows found with label_end_date <= {effective_cutoff}")

    target_dir = out_dir or (PROJECT_ROOT / "baselines" / prefix)
    target_dir.mkdir(parents=True, exist_ok=True)
    freeze_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    specs = [
        (f"{prefix}-Full", DAILY_FEATURE_COLS, target_dir / f"{prefix}_full.joblib"),
        (f"{prefix}-Tech", TECH_ONLY_COLS, target_dir / f"{prefix}_tech.joblib"),
    ]
    models_meta: dict[str, dict] = {}
    for name, cols, artifact_path in specs:
        clf = make_hgb_classifier()
        clf.fit(train_df[cols], train_df["target"])
        bundle = {
            "model_version": name,
            "is_approved_v1": bool(is_approved_v1),
            "feature_cols": cols,
            "classes": [int(c) for c in clf.classes_],
            "hgb_params": DEFAULT_HGB_PARAMS,
            "train_cutoff_date": effective_cutoff,
            "train_max_signal_date": str(train_df["date"].max()),
            "train_max_label_end_date": str(train_df["label_end_date"].max()),
            "train_rows": int(len(train_df)),
            "model": clf,
        }
        joblib.dump(bundle, artifact_path)
        models_meta[name] = {
            "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256_file(artifact_path),
            "n_features": len(cols),
            "feature_cols": cols,
        }

    manifest = {
        "freeze_ts_utc": freeze_ts,
        "is_approved_v1": bool(is_approved_v1),
        "train_cutoff_date": effective_cutoff,
        "train_max_signal_date": str(train_df["date"].max()),
        "train_max_label_end_date": str(train_df["label_end_date"].max()),
        "train_rows": int(len(train_df)),
        "hgb_params": DEFAULT_HGB_PARAMS,
        "models": models_meta,
    }
    manifest_path = target_dir / f"{prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & freeze purged HGB Full/Tech model pair.")
    parser.add_argument("--cutoff", default=None, help="Purged label_end_date cutoff (YYYY-MM-DD).")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to baselines/<prefix>).")
    parser.add_argument("--prefix", default="v0_9", help="Artifact prefix (e.g. base_2025, v1).")
    parser.add_argument("--approved-v1", action="store_true", help="Mark manifest as approved Model V1.")
    args = parser.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else None
    manifest = freeze_purged_model_pair(
        cutoff_date=args.cutoff,
        out_dir=out_dir,
        prefix=args.prefix,
        is_approved_v1=args.approved_v1,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
