"""Purged rolling-origin comparisons for the five-session experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES

MODEL_NAMES = ("historical_rate", "logistic", "hgb")


def split_fold(
    examples: pd.DataFrame, year: int, calibration_months: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_start = pd.Timestamp(year, 1, 1)
    test_end = pd.Timestamp(year + 1, 1, 1)
    calibration_start = test_start - pd.DateOffset(months=calibration_months)
    dates, outcomes = examples["date"], examples["target_date"]
    labeled = examples["up"].notna()
    train = examples[labeled & dates.lt(calibration_start) & outcomes.lt(calibration_start)]
    calibration = examples[
        labeled & dates.ge(calibration_start) & dates.lt(test_start) & outcomes.lt(test_start)
    ]
    test = examples[
        labeled & dates.ge(test_start) & dates.lt(test_end) & outcomes.lt(test_end)
    ]
    return train, calibration, test


def targets(rows: pd.DataFrame) -> np.ndarray:
    return rows["up"].to_numpy(dtype=np.int8)


def log_odds(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def fit_candidates(
    train: pd.DataFrame, calibration: pd.DataFrame, config: dict,
) -> dict:
    equities = train[train["cohort"].eq("equity")]
    calibration_equities = calibration[calibration["cohort"].eq("equity")]
    for rows in (equities, calibration_equities):
        if rows["up"].nunique() != 2:
            raise ValueError("Insufficient labeled equity observations for both price classes")

    # The rate benchmark uses the same recent window as calibration and can
    # reflect each cohort's base rate without fitting either equity classifier to ETFs.
    rates = {cohort: float(rows["up"].astype(float).mean())
             for cohort, rows in calibration.groupby("cohort")}
    estimators = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
        "hgb": HistGradientBoostingClassifier(random_state=config["seed"], **config["hgb"]),
    }
    candidates = {}
    columns = list(FEATURES)
    for name, estimator in estimators.items():
        estimator.fit(equities[columns], targets(equities))
        raw_probability = estimator.predict_proba(calibration_equities[columns])[:, 1]
        calibrator = LogisticRegression(C=1e6).fit(
            log_odds(raw_probability), targets(calibration_equities)
        )
        candidates[name] = {"estimator": estimator, "calibrator": calibrator}
    return {"historical_rate": rates, "models": candidates}


def score_candidates(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    output = rows[[
        "date", "target_date", "ticker", "cohort", "reference_close", "target_close",
        "forward_return", "up",
    ]].copy()
    rates = bundle["historical_rate"]
    output["p_up_historical_rate"] = rows["cohort"].map(rates).fillna(rates["equity"])
    for name, candidate in bundle["models"].items():
        raw_probability = candidate["estimator"].predict_proba(rows[list(FEATURES)])[:, 1]
        output[f"p_up_{name}"] = candidate["calibrator"].predict_proba(log_odds(raw_probability))[:, 1]
    return output


def probability_metrics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"rows": 0, "sessions": 0, "models": {}}
    y = targets(rows)
    metrics = {}
    for name in MODEL_NAMES:
        p = rows[f"p_up_{name}"].to_numpy()
        reliability = []
        # Report occupied ten-percentage-point bins with their actual sample sizes.
        bins = np.minimum((p * 10).astype(int), 9)
        for index in np.unique(bins):
            in_bin = bins == index
            reliability.append({
                "bin": int(index),
                "rows": int(in_bin.sum()),
                "mean_probability": float(p[in_bin].mean()),
                "observed_up_rate": float(y[in_bin].mean()),
            })
        metrics[name] = {
            "brier": float(brier_score_loss(y, p, pos_label=1)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
            "accuracy_at_0_5": float(((p >= 0.5) == y).mean()),
            "mean_probability": float(p.mean()),
            "reliability": reliability,
        }
    return {
        "rows": len(rows),
        "sessions": rows["date"].nunique(),
        "observed_up_rate": float(y.mean()),
        "flat_rows": int(rows["forward_return"].eq(0).sum()),
        "models": metrics,
    }


def paired_brier_gain(
    rows: pd.DataFrame, model: str, benchmark: str, config: dict,
) -> dict:
    """Positive gains favor the candidate. Resample blocks of whole dates."""
    y = targets(rows)
    improvement = (rows[f"p_up_{benchmark}"].to_numpy() - y) ** 2
    improvement -= (rows[f"p_up_{model}"].to_numpy() - y) ** 2
    days = pd.Series(improvement).groupby(rows["date"].to_numpy(), sort=True).agg(["sum", "size"])
    counts = days["size"].to_numpy()
    sums = days["sum"].to_numpy()
    block = min(config["bootstrap_block_sessions"], len(days))
    rng = np.random.default_rng(config["seed"])
    offsets = np.arange(block)
    starts = rng.integers(
        0, len(days),
        (config["bootstrap_repetitions"], int(np.ceil(len(days) / block))),
    )
    samples = ((starts[:, :, None] + offsets) % len(days)).reshape(starts.shape[0], -1)
    samples = samples[:, :len(days)]
    draws = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return {
        "brier_gain": float(improvement.mean()),
        "ci_95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }
