"""Backward-compatible alias for src.models.train_hgb (HistGradientBoostingClassifier).

Kept for compatibility with older scripts; new code should import from src.models.train_hgb.
"""

from src.models.train_hgb import (
    DAILY_FEATURE_COLS,
    DEFAULT_HGB_PARAMS,
    NEWS_ONLY_COLS,
    TECH_ONLY_COLS,
    load_audited_daily_dataset,
    make_hgb_classifier,
    run_purged_walk_forward_predictions,
)

__all__ = [
    "DAILY_FEATURE_COLS",
    "DEFAULT_HGB_PARAMS",
    "NEWS_ONLY_COLS",
    "TECH_ONLY_COLS",
    "load_audited_daily_dataset",
    "make_hgb_classifier",
    "run_purged_walk_forward_predictions",
]
