"""Automated unit tests for Phase 1.9A decision separation & simulator accounting invariants."""

from __future__ import annotations

import unittest

import pandas as pd

from src.backtest.metrics import compute_portfolio_metrics
from src.backtest.portfolio_sim import SimConfig, simulate_portfolio
from src.strategy.decision_policy import Decision, SignalInput, evaluate_decision


class TestDecisionPolicyAndSimulator(unittest.TestCase):
    def test_exit_never_auto_converts_to_short_and_applies_without_fno(self) -> None:
        res = evaluate_decision(
            SignalInput(
                ticker="TEJASNET",
                p_rise=0.20,
                p_fall=0.62,
                p_neutral=0.18,
                in_portfolio=True,
                is_fno=False,
                news_score_7d=-0.30,
            )
        )
        self.assertEqual(res.decision, Decision.EXIT)

        res_non_fno = evaluate_decision(
            SignalInput(
                ticker="TEJASNET",
                p_rise=0.20,
                p_fall=0.62,
                p_neutral=0.18,
                in_portfolio=False,
                is_fno=False,
                avg_turnover_inr=50_000_000,
            )
        )
        self.assertEqual(res_non_fno.decision, Decision.NO_TRADE)

        res_fno = evaluate_decision(
            SignalInput(
                ticker="TATASTEEL",
                p_rise=0.20,
                p_fall=0.62,
                p_neutral=0.18,
                in_portfolio=False,
                is_fno=True,
                avg_turnover_inr=50_000_000,
            )
        )
        self.assertEqual(res_fno.decision, Decision.SHORT)

    def test_conservative_sl_before_tp_and_sector_cap_and_reconciliation(self) -> None:
        dates = [
            "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06",
            "2026-01-07", "2026-01-08", "2026-01-09",
        ]
        mkt = []
        for i, d in enumerate(dates):
            if i == 5:
                mkt.append({"date": d, "ticker": "AAA", "open": 100.0, "high": 106.0, "low": 97.0, "close": 104.0, "volume": 1_000_000})
            else:
                mkt.append({"date": d, "ticker": "AAA", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1_000_000})
            for sym in ["S1", "S2", "S3", "S4", "S5", "S6"]:
                mkt.append({"date": d, "ticker": sym, "open": 100.0, "high": 101.0, "low": 99.5, "close": 100.5, "volume": 1_000_000})

        mkt_df = pd.DataFrame(mkt)
        bench_df = pd.DataFrame([{"date": d, "close": 25000.0 + idx * 100} for idx, d in enumerate(dates)])

        sigs = pd.DataFrame(
            [
                {"signal_date": "2026-01-07", "execution_date": "2026-01-08", "ticker": "AAA", "sector": "Metals", "side": "LONG", "prob": 0.65, "prev_close": 100.0, "is_fno": 1},
                *[{"signal_date": "2026-01-07", "execution_date": "2026-01-08", "ticker": s, "sector": "Tech", "side": "LONG", "prob": 0.60 - idx * 0.01, "prev_close": 100.0, "is_fno": 1} for idx, s in enumerate(["S1", "S2", "S3", "S4", "S5", "S6"])],
            ]
        )
        cfg = SimConfig(start_date="2026-01-01", end_date="2026-01-09", round_trip_cost_pct=0.30)
        out = simulate_portfolio(sigs, mkt_df, bench_df, cfg)
        metrics = compute_portfolio_metrics(out)

        # Conservative Day 1 SL before TP
        aaa_trade = out["trades"][out["trades"]["ticker"] == "AAA"].iloc[0]
        self.assertEqual(aaa_trade["exit_reason"], "DAY1_SL")
        self.assertAlmostEqual(float(aaa_trade["gross_ret_pct"]), -2.0)
        self.assertAlmostEqual(float(aaa_trade["cost_inr"]), 150.0)  # 0.30% of 50,000

        # Sector cap rejected 6th Tech stock
        self.assertIn("SECTOR_CAP", out["rejected"]["reason"].tolist())

        # End-of-test liquidation & exact rupee reconciliation
        self.assertIn("EOT_LIQ", out["trades"]["exit_reason"].tolist())
        self.assertTrue(out["reconciliation"]["ok"])
        self.assertAlmostEqual(out["reconciliation"]["diff_inr"], 0.0, places=4)
        self.assertAlmostEqual(
            metrics["by_exit_year"]["2026"]["net_pnl_inr"],
            out["reconciliation"]["realized_pnl_inr"],
            places=2,
        )
        # Common calendar spans all 7 dates including inactive days
        self.assertEqual(metrics["portfolio"]["calendar_days"], 7)

    def test_gap_through_sl_circuit_lock_and_deterministic_replay(self) -> None:
        dates = [
            "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06",
            "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12",
        ]
        mkt = []
        for i, d in enumerate(dates):
            # GAPCO: enters Jan 8 @ 100, Jan 9 gaps down to Open=92 (-8%, worse than -2% SL)
            if d == "2026-01-09":
                mkt.append({"date": d, "ticker": "GAPCO", "open": 92.0, "high": 93.0, "low": 91.0, "close": 92.5, "volume": 1_000_000})
            else:
                mkt.append({"date": d, "ticker": "GAPCO", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1_000_000})

            # LOCKCO: enters Jan 8 @ 100, Jan 9 locks -5% lower circuit (H==L==95), Jan 12 opens 94
            if d == "2026-01-09":
                mkt.append({"date": d, "ticker": "LOCKCO", "open": 95.0, "high": 95.0, "low": 95.0, "close": 95.0, "volume": 1_000_000})
            elif d == "2026-01-12":
                mkt.append({"date": d, "ticker": "LOCKCO", "open": 94.0, "high": 95.0, "low": 93.5, "close": 94.5, "volume": 1_000_000})
            else:
                mkt.append({"date": d, "ticker": "LOCKCO", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1_000_000})

        mkt_df = pd.DataFrame(mkt)
        bench_df = pd.DataFrame([{"date": d, "close": 25000.0} for d in dates])
        sigs = pd.DataFrame(
            [
                {"signal_date": "2026-01-07", "execution_date": "2026-01-08", "ticker": "GAPCO", "sector": "IT", "side": "LONG", "prob": 0.60, "prev_close": 100.0, "atr_14_pct": 4.0, "is_fno": 1},
                {"signal_date": "2026-01-07", "execution_date": "2026-01-08", "ticker": "LOCKCO", "sector": "Auto", "side": "LONG", "prob": 0.58, "prev_close": 100.0, "atr_14_pct": 2.0, "is_fno": 1},
                # Duplicate ticker & missing bar
                {"signal_date": "2026-01-07", "execution_date": "2026-01-08", "ticker": "GAPCO", "sector": "IT", "side": "LONG", "prob": 0.57, "prev_close": 100.0, "atr_14_pct": 4.0, "is_fno": 1},
                {"signal_date": "2026-01-07", "execution_date": "2026-01-08", "ticker": "MISSING", "sector": "IT", "side": "LONG", "prob": 0.56, "prev_close": 100.0, "atr_14_pct": 2.0, "is_fno": 1},
            ]
        )

        cfg = SimConfig(start_date="2026-01-01", end_date="2026-01-12", round_trip_cost_pct=0.30, atr_sl_mult=1.0, risk_budget_pct=0.002)
        out1 = simulate_portfolio(sigs, mkt_df, bench_df, cfg)
        out2 = simulate_portfolio(sigs, mkt_df, bench_df, cfg)

        # Deterministic replay
        self.assertEqual(out1["reconciliation"], out2["reconciliation"])

        # Risk-budget sizing: GAPCO has ATR=4% -> risk_cap = 2000/0.04 = 50,000; LOCKCO ATR=2% -> 100,000 capped at 50,000
        gap_trade = out1["trades"][out1["trades"]["ticker"] == "GAPCO"].iloc[0]
        self.assertEqual(gap_trade["exit_reason"], "GAP_SL")
        self.assertAlmostEqual(float(gap_trade["exit_price"]), 92.0)  # Filled at gap open, not -4%

        # Circuit lock prevents exit on Jan 9, exits on Jan 12 GAP_SL at 94
        lock_trade = out1["trades"][out1["trades"]["ticker"] == "LOCKCO"].iloc[0]
        self.assertEqual(lock_trade["exit_date"], "2026-01-12")
        self.assertAlmostEqual(float(lock_trade["exit_price"]), 94.0)

        rej = out1["rejected"]["reason"].tolist()
        self.assertIn("DUPLICATE_TICKER", rej)
        self.assertIn("NO_EXEC_BAR", rej)


if __name__ == "__main__":
    unittest.main()
