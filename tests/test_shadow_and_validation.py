"""Unit tests for shadow logger immutability and counterfactual SL recovery."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.backtest.run_phase1_9_validation import _counterfactual_sl_recovery
from src.shadow.freeze_and_log import ensure_shadow_table


class TestShadowAndValidation(unittest.TestCase):
    def test_shadow_table_append_only_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_shadow.db"
            conn = sqlite3.connect(db_path)
            try:
                ensure_shadow_table(conn)
                row = (
                    "run-1", "V0.9-Tech", "hash123", "2026-12-10T03:00:00Z",
                    "2026-12-10", "2026-12-11", "TATASTEEL",
                    0.20, 0.25, 0.55, "BUY", '{"ret_1d": 1.0}',
                    None, None, None, None, None,
                )
                sql = """
                    INSERT OR IGNORE INTO shadow_predictions (
                        run_id, model_version, model_hash, is_approved_v1,
                        prediction_ts_utc, signal_date, execution_date, ticker,
                        p_fall, p_neutral, p_rise, decision, features_json,
                        entry_open_t1, outcome_abs_ret_5d, outcome_ar_5d, mae_5d, mfe_5d
                    ) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """
                c1 = conn.execute(sql, row)
                # Attempt overwrite with different probability for same (model_version, signal_date, ticker)
                row_dup = (
                    "run-2", "V0.9-Tech", "hash123", "2026-12-10T04:00:00Z",
                    "2026-12-10", "2026-12-11", "TATASTEEL",
                    0.40, 0.40, 0.20, "NO_TRADE", '{"ret_1d": 1.0}',
                    None, None, None, None, None,
                )
                c2 = conn.execute(sql, row_dup)
                conn.commit()
                self.assertEqual(c1.rowcount, 1)
                self.assertEqual(c2.rowcount, 0)
                stored = conn.execute("SELECT run_id, p_rise, decision FROM shadow_predictions").fetchone()
                self.assertEqual(stored, ("run-1", 0.55, "BUY"))
            finally:
                conn.close()

    def test_counterfactual_sl_recovery(self) -> None:
        # Stock stopped out on Day 1 at -2%, then recovers above entry on Day 3 and ends Day 5 at +4%
        sim_e0 = {
            "trades": pd.DataFrame(
                [
                    {
                        "signal_date": "2024-01-01",
                        "entry_date": "2024-01-02",
                        "exit_date": "2024-01-02",
                        "ticker": "ABC",
                        "entry_price": 100.0,
                        "gross_ret_pct": -2.0,
                        "net_ret_pct": -2.3,
                        "exit_reason": "DAY1_SL",
                        "prob": 0.60,
                    }
                ]
            )
        }
        oos_df = pd.DataFrame(
            [
                {
                    "date": "2024-01-01",
                    "ticker": "ABC",
                    "atr_14_pct": 2.5,
                    "vix_regime": "Low (<13)",
                    "stock_trend": "Uptrend (>SMA50)",
                    "nifty_regime": "Nifty Bull (>SMA50)",
                    "p_rise": 0.60,
                }
            ]
        )
        market_df = pd.DataFrame(
            [
                {"date": "2024-01-02", "ticker": "ABC", "open": 100.0, "high": 100.5, "low": 97.5, "close": 98.0, "volume": 100000},
                {"date": "2024-01-03", "ticker": "ABC", "open": 98.0, "high": 99.5, "low": 97.0, "close": 99.0, "volume": 100000},
                {"date": "2024-01-04", "ticker": "ABC", "open": 99.0, "high": 101.5, "low": 98.5, "close": 101.0, "volume": 100000},
                {"date": "2024-01-05", "ticker": "ABC", "open": 101.0, "high": 103.0, "low": 100.5, "close": 102.5, "volume": 100000},
                {"date": "2024-01-08", "ticker": "ABC", "open": 102.5, "high": 105.5, "low": 102.0, "close": 104.0, "volume": 100000},
            ]
        )
        res = _counterfactual_sl_recovery(sim_e0, oos_df, market_df, cost_pct=0.30)
        self.assertEqual(res["n_sl_trades"], 1)
        self.assertEqual(res["pct_recovered_above_entry_5d"], 100.0)
        self.assertEqual(res["pct_day5_profitable_after_cost"], 100.0)
        self.assertEqual(res["pct_reached_5pct_tp_5d"], 100.0)
        self.assertAlmostEqual(res["mean_day5_net_ret_pct"], 3.7, places=2)


if __name__ == "__main__":
    unittest.main()
