"""Universal Temporal Integrity Contract (Sub-Phase 1.3).

Enforces explicit observation, availability, feature cutoff, execution, and label-end
timestamps so zero future information can enter features or walk-forward training folds.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))

# Indian exchange assets close at 15:30 IST (10:00Z) on the observation date.
# US / Global commodity / FX daily bars on Yahoo Finance settle after 15:30 IST
# (up to ~02:30 IST next calendar day = 21:00Z on date T -> 02:30 IST on T+1).
INDIAN_SESSION_SYMBOLS = {"^NSEI", "^INDIAVIX"}


class TemporalLeakageError(RuntimeError):
    """Raised when a feature or label violates point-in-time availability."""


def market_close_utc(trade_date: str) -> str:
    """Return 15:30 IST close in UTC ISO format for an NSE trading date."""
    dt_ist = datetime.strptime(trade_date, "%Y-%m-%d").replace(hour=15, minute=30, tzinfo=IST)
    return dt_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def premarket_cutoff_utc(execution_date: str) -> str:
    """Return 08:45 IST pre-market feature cutoff in UTC for execution_date Open."""
    dt_ist = datetime.strptime(execution_date, "%Y-%m-%d").replace(hour=8, minute=45, tzinfo=IST)
    return dt_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def macro_available_at_utc(symbol: str, obs_date: str) -> str:
    """Return earliest UTC timestamp when macro bar obs_date is settled and observable."""
    dt = datetime.strptime(obs_date, "%Y-%m-%d")
    if symbol in INDIAN_SESSION_SYMBOLS:
        dt_ist = dt.replace(hour=15, minute=30, tzinfo=IST)
    else:
        # US equity/yield & global commodity/FX bars settle up to 02:30 IST next calendar day
        dt_ist = (dt + timedelta(days=1)).replace(hour=2, minute=30, tzinfo=IST)
    return dt_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assert_no_future_leakage(
    available_timestamps: pd.Series | list[str],
    cutoff_timestamps: pd.Series | list[str] | str,
    context: str = "feature join",
) -> None:
    """Raise TemporalLeakageError if any available_at timestamp exceeds its feature_cutoff."""
    avail = pd.Series(list(available_timestamps), dtype="string")
    if isinstance(cutoff_timestamps, str):
        cut = pd.Series([cutoff_timestamps] * len(avail), dtype="string")
    else:
        cut = pd.Series(list(cutoff_timestamps), dtype="string")

    mask = avail.notna() & cut.notna() & (avail > cut)
    if bool(mask.any()):
        bad_idx = mask[mask].index[0]
        raise TemporalLeakageError(
            f"Temporal leakage detected in {context}: available_at={avail.iloc[bad_idx]} > cutoff={cut.iloc[bad_idx]}"
        )


def purge_walk_forward_train(
    df: pd.DataFrame,
    train_mask: pd.Series,
    val_start_date: str,
    label_end_col: str = "label_end_date",
) -> pd.Series:
    """Purge any training rows whose 5-day label window overlaps val_start_date."""
    if label_end_col not in df.columns:
        raise TemporalLeakageError(f"Missing {label_end_col} for purged walk-forward split.")
    purged_mask = train_mask & df[label_end_col].notna() & (df[label_end_col] < val_start_date)
    return purged_mask


def align_point_in_time_macro(
    decision_dates: list[str],
    decision_cutoffs: list[str],
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge macro_daily strictly using available_at_utc <= feature_cutoff_utc (zero leakage)."""
    symbol_col_map = {
        "^NSEI": ("nifty_ret_1d", "pct_change"),
        "^INDIAVIX": ("india_vix", "close"),
        "BZ=F": ("brent_ret_1d", "pct_change"),
        "INR=X": ("usdinr_ret_1d", "pct_change"),
        "GC=F": ("gold_ret_1d", "pct_change"),
    }

    if macro_df.empty:
        empty_out = pd.DataFrame({"date": decision_dates, "feature_cutoff_utc": decision_cutoffs})
        for out_col, _ in symbol_col_map.values():
            empty_out[out_col] = np.nan
        return empty_out

    work_macro = macro_df.copy()
    work_macro["available_at_utc"] = [
        macro_available_at_utc(sym, d)
        for sym, d in zip(work_macro["symbol"], work_macro["date"])
    ]

    base_df = pd.DataFrame(
        {"date": decision_dates, "feature_cutoff_utc": decision_cutoffs}
    ).sort_values("feature_cutoff_utc")

    base_df["_cut_dt"] = pd.to_datetime(base_df["feature_cutoff_utc"], utc=True)

    out = base_df[["date", "feature_cutoff_utc", "_cut_dt"]].copy()

    for sym, (out_col, val_col) in symbol_col_map.items():
        sub = work_macro[work_macro["symbol"] == sym].copy()
        if sub.empty:
            out[out_col] = pd.NA
            continue
        sub["_avail_dt"] = pd.to_datetime(sub["available_at_utc"], utc=True)
        sub = sub.sort_values("_avail_dt")
        merged = pd.merge_asof(
            out[["_cut_dt"]],
            sub[["_avail_dt", "available_at_utc", val_col]],
            left_on="_cut_dt",
            right_on="_avail_dt",
            direction="backward",
        )
        # Verify point-in-time invariant explicitly
        assert_no_future_leakage(
            merged["available_at_utc"].fillna(""),
            out["feature_cutoff_utc"],
            context=f"macro:{sym}",
        )
        out[out_col] = merged[val_col].values

    return out.drop(columns=["_cut_dt"]).sort_values("date").reset_index(drop=True)
