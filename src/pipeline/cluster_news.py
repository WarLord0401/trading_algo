"""Sub-Phase 1.4: Causal (Past-Only) 48-Hour News Clustering & Scope Classification."""

from __future__ import annotations

import json
import re
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

from src.db.database import DEFAULT_DB_PATH, get_connection, init_db

STOPWORDS = {
    "the", "a", "an", "in", "on", "at", "of", "for", "to", "and", "or", "is", "are",
    "was", "were", "as", "by", "with", "from", "that", "this", "its", "it", "be",
    "today", "share", "shares", "stock", "stocks", "price", "prices", "ltd", "limited",
    "news", "live", "updates", "report", "says", "amid", "after", "over", "into",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def cluster_and_classify_events(
    db_path: Path = DEFAULT_DB_PATH,
    window_hours: int = 48,
    sim_threshold: float = 0.42,
) -> dict[str, int]:
    """Strictly causal clustering over events_log sorted chronologically (no future peek)."""
    init_db(db_path)

    with get_connection(db_path) as conn:
        events = conn.execute(
            "SELECT id, published_at, pillar, headline, tickers_mentioned FROM events_log ORDER BY published_at ASC, id ASC;"
        ).fetchall()

        direct_event_ids = {
            r["event_id"]
            for r in conn.execute(
                "SELECT DISTINCT event_id FROM event_stock_links WHERE link_type = 'direct';"
            ).fetchall()
        }
        sector_counts_rows = conn.execute(
            """
            SELECT l.event_id, COUNT(DISTINCT i.sector) AS sec_cnt
            FROM event_stock_links l
            JOIN instruments i ON i.ticker = l.ticker
            WHERE l.link_type = 'macro_exposure'
            GROUP BY l.event_id;
            """
        ).fetchall()
        sector_cnt_map = {r["event_id"]: r["sec_cnt"] for r in sector_counts_rows}

    # Sliding window of past-only cluster representatives: (cluster_id, dt, pillar, tokens)
    recent_reps: deque[tuple[int, datetime, str, set[str]]] = deque()
    next_cluster_id = 1
    updates: list[tuple[str, str, int, int, int]] = []

    rep_count = 0
    dup_count = 0
    scope_counts = {"direct_corporate": 0, "sector": 0, "macro": 0}

    for ev in events:
        ev_id = ev["id"]
        pub_str = ev["published_at"]
        try:
            dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
        except ValueError:
            dt = datetime(2022, 1, 1)

        # Evict clusters older than 48h strictly behind current timestamp
        cutoff_dt = dt - timedelta(hours=window_hours)
        while recent_reps and recent_reps[0][1] < cutoff_dt:
            recent_reps.popleft()

        tokens = _tokenize(ev["headline"] or "")
        pillar = ev["pillar"] or "policy_corporate"

        matched_cluster: int | None = None
        best_sim = 0.0
        for cid, _cdt, cpillar, ctokens in recent_reps:
            thresh = sim_threshold if cpillar == pillar else (sim_threshold + 0.12)
            sim = _jaccard(tokens, ctokens)
            if sim >= thresh and sim > best_sim:
                best_sim = sim
                matched_cluster = cid

        if matched_cluster is not None:
            cluster_id = matched_cluster
            is_rep = 0
            dup_count += 1
        else:
            cluster_id = next_cluster_id
            next_cluster_id += 1
            is_rep = 1
            rep_count += 1
            recent_reps.append((cluster_id, dt, pillar, tokens))

        # Determine event_scope
        has_direct = ev_id in direct_event_ids
        if not has_direct:
            try:
                has_direct = len(json.loads(ev["tickers_mentioned"] or "[]")) > 0
            except json.JSONDecodeError:
                pass

        if has_direct:
            scope = "direct_corporate"
        elif 0 < sector_cnt_map.get(ev_id, 0) <= 3:
            scope = "sector"
        else:
            scope = "macro"

        scope_counts[scope] += 1
        updates.append((pub_str, scope, cluster_id, is_rep, ev_id))

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            UPDATE events_log
            SET available_at_utc = ?,
                event_scope = ?,
                event_cluster_id = ?,
                is_cluster_rep = ?
            WHERE id = ?;
            """,
            updates,
        )

    return {
        "total_events": len(events),
        "unique_clusters": rep_count,
        "duplicate_articles": dup_count,
        **scope_counts,
    }


if __name__ == "__main__":
    stats = cluster_and_classify_events()
    print("Sub-Phase 1.4 News Clustering & Scope Summary:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
