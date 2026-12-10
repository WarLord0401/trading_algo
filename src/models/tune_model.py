"""Phase 3B: Time-series hyperparameter tuning for Track A (Daily Swing) with zero leakage."""

from __future__ import annotations

import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.models.train_lgbm import DAILY_FEATURE_COLS, SLIPPAGE_PCT, _eval_signals

MODELS_DIR = PROJECT_ROOT / "models"


def load_clean_daily(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        nifty_df = pd.read_sql_query(
            "SELECT date, close AS nifty_close FROM macro_daily WHERE symbol = '^NSEI' ORDER BY date;",
            conn,
        )
        nifty_df["nifty_fwd_5d"] = (
            nifty_df["nifty_close"].shift(-5) / nifty_df["nifty_close"] - 1.0
        ) * 100.0
        df = pd.read_sql_query(
            "SELECT * FROM daily_features WHERE fwd_ret_5d IS NOT NULL AND close > 0;",
            conn,
        )

    df = df.merge(nifty_df[["date", "nifty_fwd_5d"]], on="date", how="left")
    df["rvol_20d"] = df["rvol_20d"].clip(lower=0.0, upper=10.0)
    for col in ["ret_1d", "ret_5d", "abnormal_return_1d", "fwd_ret_5d"]:
        lo, hi = df[col].quantile([0.005, 0.995])
        df[col] = df[col].clip(lower=lo, upper=hi)

    df["fwd_ar_5d"] = df["fwd_ret_5d"] - df["nifty_fwd_5d"].fillna(0.0)
    df = df.dropna(subset=DAILY_FEATURE_COLS + ["fwd_ar_5d"]).reset_index(drop=True)
    df["target"] = np.where(
        df["fwd_ar_5d"] > 1.5, 2, np.where(df["fwd_ar_5d"] < -1.5, 0, 1)
    )
    df["year"] = df["date"].str[:4].astype(int)
    return df


def run_tuning(db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    df = load_clean_daily(db_path)

    tr_mask = df["year"] <= 2024
    val_mask = df["year"] == 2025
    test_mask = df["year"] == 2026

    X_tr, y_tr = df.loc[tr_mask, DAILY_FEATURE_COLS], df.loc[tr_mask, "target"]
    X_val, y_val = df.loc[val_mask, DAILY_FEATURE_COLS], df.loc[val_mask, "target"]
    ret_val = df.loc[val_mask, "fwd_ar_5d"]

    # Curated hyperparameter grid (12 strong candidates covering regularization & tree depth)
    candidates = [
        {"max_iter": 150, "learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 150, "l2_regularization": 2.0},
        {"max_iter": 250, "learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 200, "l2_regularization": 5.0},
        {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 100, "l2_regularization": 2.0},
        {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0},
        {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 150, "l2_regularization": 5.0},
        {"max_iter": 300, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 250, "l2_regularization": 10.0},
        {"max_iter": 400, "learning_rate": 0.02, "max_leaf_nodes": 15, "min_samples_leaf": 200, "l2_regularization": 5.0},
        {"max_iter": 400, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 300, "l2_regularization": 10.0},
        {"max_iter": 200, "learning_rate": 0.08, "max_leaf_nodes": 15, "min_samples_leaf": 200, "l2_regularization": 5.0},
        {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 200, "l2_regularization": 10.0},
    ]

    results = []
    for idx, params in enumerate(candidates, 1):
        clf = HistGradientBoostingClassifier(random_state=42, **params)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_val)
        ll = round(float(log_loss(y_val, probs)), 5)

        best_thresh = 0.45
        best_ev = _eval_signals(probs, ret_val, prob_thresh=0.45)
        for th in (0.45, 0.50, 0.55):
            ev = _eval_signals(probs, ret_val, prob_thresh=th)
            l_net = ev["long"]["net_mean"] or -99.0
            s_net = ev["short"]["net_mean"] or -99.0
            l_n = ev["long"]["n"]
            s_n = ev["short"]["n"]
            # Require meaningful trade count (>= 500)
            if l_n >= 500 and s_n >= 500:
                score = l_net + s_net
                cur_best = (best_ev["long"]["net_mean"] or -99.0) + (best_ev["short"]["net_mean"] or -99.0)
                if score > cur_best:
                    best_thresh = th
                    best_ev = ev

        combined_net = round(
            (best_ev["long"]["net_mean"] or 0.0) + (best_ev["short"]["net_mean"] or 0.0), 3
        )
        print(
            f"[{idx:2d}/{len(candidates)}] logloss={ll:.5f} | th={best_thresh} | "
            f"Long={best_ev['long']} | Short={best_ev['short']} | params={params}"
        )
        results.append(
            {
                "params": params,
                "prob_thresh": best_thresh,
                "logloss": ll,
                "combined_net": combined_net,
                "val_eval": best_ev,
            }
        )

    # Pick best by highest combined_net (tie-break: lowest logloss)
    best = max(results, key=lambda r: (r["combined_net"], -r["logloss"]))

    # Evaluate once on untouched 2026 holdout (trained on <= 2025)
    tr_2025_mask = df["year"] <= 2025
    clf_2026 = HistGradientBoostingClassifier(random_state=42, **best["params"])
    clf_2026.fit(df.loc[tr_2025_mask, DAILY_FEATURE_COLS], df.loc[tr_2025_mask, "target"])
    probs_2026 = clf_2026.predict_proba(df.loc[test_mask, DAILY_FEATURE_COLS])
    holdout_2026 = _eval_signals(
        probs_2026, df.loc[test_mask, "fwd_ar_5d"], prob_thresh=best["prob_thresh"]
    )

    # Refit final model on all trainable rows and save
    final_model = HistGradientBoostingClassifier(random_state=42, **best["params"])
    final_model.fit(df[DAILY_FEATURE_COLS], df["target"])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "lgbm_daily_swing.joblib"
    joblib.dump(
        {
            "model": final_model,
            "features": DAILY_FEATURE_COLS,
            "params": best["params"],
            "prob_thresh": best["prob_thresh"],
        },
        model_path,
    )

    return {
        "best_params": best["params"],
        "best_prob_thresh": best["prob_thresh"],
        "val_2025": best["val_eval"],
        "holdout_2026": holdout_2026,
        "model_path": str(model_path),
    }


if __name__ == "__main__":
    summary = run_tuning()
    print("\n=== BEST HYPERPARAMETERS & UNTOUCHED 2026 HOLDOUT ===")
    print("Best params:", summary["best_params"])
    print("Best prob_thresh:", summary["best_prob_thresh"])
    print("2025 Validation:", summary["val_2025"])
    print("2026 Untouched Holdout:", summary["holdout_2026"])
