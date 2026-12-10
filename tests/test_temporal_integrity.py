"""Automated Leakage-Rejection & Temporal Integrity Tests (Sub-Phase 1.3 & 1.4)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.db.database import get_connection, init_db
from src.pipeline.build_features import build_daily_features
from src.pipeline.cluster_news import cluster_and_classify_events
from src.pipeline.temporal import (
    TemporalLeakageError,
    align_point_in_time_macro,
    assert_no_future_leakage,
    macro_available_at_utc,
    premarket_cutoff_utc,
    purge_walk_forward_train,
)


class TestTemporalIntegrity(unittest.TestCase):
    def test_macro_us_vs_india_availability(self) -> None:
        # Indian Nifty closes at 15:30 IST (10:00Z) on Dec 8 -> available before Dec 8 15:30 IST
        nifty_avail = macro_available_at_utc("^NSEI", "2026-12-08")
        self.assertEqual(nifty_avail, "2026-12-08T10:00:00Z")

        # US S&P 500 & Brent on Dec 8 settle at 02:30 IST on Dec 9 (21:00Z Dec 8)
        sp_avail = macro_available_at_utc("^GSPC", "2026-12-08")
        brent_avail = macro_available_at_utc("BZ=F", "2026-12-08")
        self.assertEqual(sp_avail, "2026-12-08T21:00:00Z")
        self.assertEqual(brent_avail, "2026-12-08T21:00:00Z")

        # Dec 8 15:30 IST cutoff (10:00Z) MUST REJECT Dec 8 US bar
        with self.assertRaises(TemporalLeakageError):
            assert_no_future_leakage([sp_avail], ["2026-12-08T10:00:00Z"], context="test_us_same_day")

        # Dec 9 08:45 IST pre-market cutoff (03:15Z) PERMITS Dec 8 US bar
        dec9_pre = premarket_cutoff_utc("2026-12-09")
        self.assertEqual(dec9_pre, "2026-12-09T03:15:00Z")
        assert_no_future_leakage([sp_avail], [dec9_pre], context="test_dec9_premarket")

    def test_rejects_injected_future_macro_observation(self) -> None:
        macro_df = pd.DataFrame(
            [
                {"date": "2026-12-07", "symbol": "BZ=F", "close": 70.0, "pct_change": 1.0},
                {"date": "2026-12-08", "symbol": "BZ=F", "close": 75.0, "pct_change": 7.14},
                {"date": "2026-12-09", "symbol": "BZ=F", "close": 90.0, "pct_change": 20.0},  # future!
            ]
        )
        # Predicting at Dec 9 08:45 IST MUST NOT see Dec 9 BZ=F (+20%)
        aligned = align_point_in_time_macro(
            ["2026-12-08"],
            [premarket_cutoff_utc("2026-12-09")],
            macro_df,
        )
        self.assertAlmostEqual(float(aligned["brent_ret_1d"].iloc[0]), 7.14)

    def test_purged_walk_forward_rejects_overlapping_labels(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2024-12-20", "2024-12-27", "2024-12-30", "2025-01-02"],
                "label_end_date": ["2024-12-27", "2025-01-03", "2025-01-06", "2025-01-09"],
            }
        )
        train_mask = df["date"] < "2025-01-01"
        purged = purge_walk_forward_train(df, train_mask, val_start_date="2025-01-01")
        kept_dates = df.loc[purged, "date"].tolist()
        # Only 2024-12-20 (whose label ends 2024-12-27 < 2025-01-01) survives purging
        self.assertEqual(kept_dates, ["2024-12-20"])

    def test_pipeline_rejects_future_news_and_pre_listing_rows(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "test.db"
            init_db(db_path)
            conn = get_connection(db_path)
            try:
                conn.execute(
                    "INSERT INTO instruments (ticker, yf_symbol, company_name, sector, is_active) VALUES ('TESTCO', 'TESTCO.NS', 'Test Co', 'IT', 1);"
                )
                conn.execute(
                    "INSERT INTO instrument_lifecycle (ticker, status, listed_date) VALUES ('TESTCO', 'ACTIVE', '2026-12-02');"
                )
                dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"]
                for i, d in enumerate(dates):
                    conn.execute(
                        "INSERT INTO market_daily (date, ticker, open, high, low, close, adj_close, volume) VALUES (?, 'TESTCO', ?, ?, ?, ?, ?, 1000);",
                        (d, 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 101.0 + i),
                    )
                conn.execute(
                    "INSERT INTO events_log (id, published_at, pillar, source, headline, url_hash) VALUES (1, '2026-12-03T03:30:00Z', 'policy_corporate', 'TEST', 'TESTCO wins huge order', 'h1');"
                )
                conn.execute(
                    "INSERT INTO events_log (id, published_at, pillar, source, headline, url_hash) VALUES (2, '2026-12-03T05:30:00Z', 'policy_corporate', 'TEST', 'TESTCO wins huge order today', 'h2');"
                )
                conn.execute(
                    "INSERT INTO event_stock_links (event_id, ticker, link_type, impact_weight, polarity, surprise_score, effective_trade_date) VALUES (1, 'TESTCO', 'direct', 1.0, 1.0, 0.8, '2026-12-03');"
                )
                conn.execute(
                    "INSERT INTO event_stock_links (event_id, ticker, link_type, impact_weight, polarity, surprise_score, effective_trade_date) VALUES (2, 'TESTCO', 'direct', 1.0, 1.0, 0.8, '2026-12-03');"
                )
                conn.commit()
            finally:
                conn.close()

            cstats = cluster_and_classify_events(db_path)
            self.assertEqual(cstats["unique_clusters"], 1)
            self.assertEqual(cstats["duplicate_articles"], 1)

            build_daily_features(db_path, deduplicate_news=True)

            conn2 = get_connection(db_path)
            try:
                rows = conn2.execute(
                    "SELECT date, news_score_1d, entry_open_t1, fwd_abs_ret_5d FROM daily_features ORDER BY date;"
                ).fetchall()
                row_map = {r["date"]: dict(r) for r in rows}
            finally:
                conn2.close()

            # Pre-listing Dec 1 must be excluded
            self.assertNotIn("2026-12-01", row_map)
            # Dec 2 decision (cutoff Dec 3 08:45 IST = 03:15Z) MUST NOT see Dec 3 09:00 IST (03:30Z) news
            self.assertEqual(row_map["2026-12-02"]["news_score_1d"], 0.0)
            # Dec 3 decision (cutoff Dec 4 08:45 IST) sees ONLY 1 unique cluster (0.8), NOT 1.6
            self.assertAlmostEqual(row_map["2026-12-03"]["news_score_1d"], 0.8)
            # Dec 2 target uses T+1 Open (Dec 3 open = 102.0) -> T+5 Close (Dec 9 close = 107.0)
            self.assertAlmostEqual(row_map["2026-12-02"]["entry_open_t1"], 102.0)
            self.assertAlmostEqual(row_map["2026-12-02"]["fwd_abs_ret_5d"], ((107.0 / 102.0) - 1.0) * 100.0)


if __name__ == "__main__":
    unittest.main()
