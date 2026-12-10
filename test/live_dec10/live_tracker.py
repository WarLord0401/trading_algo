"""Live Dec 10, 2026 Tracker: Frozen Morning Forecast vs. 15-Minute Live Market Trend.

Usage:
    1. Build frozen morning forecast (uses Dec 9 close + Dec 10 pre-market news <= 09:15 IST):
       python test/live_dec10/live_tracker.py --init
    2. Compare frozen forecast against live 15m trend (run at 10:00, 10:15, 10:30... IST):
       python test/live_dec10/live_tracker.py --check
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.ingest.market_data import _clean_float, _clean_int, backfill_equities, backfill_macro
from src.ingest.news_scraper import scrape_rss_feeds
from src.models.news_sentiment import apply_scores_to_db, score_finbert
from src.pipeline.build_features import build_daily_features
from src.pipeline.map_news_to_stocks import map_all_events

LIVE_DIR = Path(__file__).resolve().parent
FORECAST_PATH = LIVE_DIR / "dec10_forecast.json"
SNAPSHOTS_PATH = LIVE_DIR / "live_snapshots.jsonl"
HTML_PATH = LIVE_DIR / "dec10_live.html"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_daily_swing.joblib"
NIFTY50_CACHE = PROJECT_ROOT / "data" / "raw" / "ind_nifty50list.csv"

IST = timezone(timedelta(hours=5, minutes=30))
TARGET_DATE = "2026-12-10"
PREV_DATE = "2026-12-09"


def _load_nifty50() -> set[str]:
    if not NIFTY50_CACHE.exists():
        r = requests.get(
            "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        r.raise_for_status()
        NIFTY50_CACHE.parent.mkdir(parents=True, exist_ok=True)
        NIFTY50_CACHE.write_text(r.text, encoding="utf-8")
    df = pd.read_csv(NIFTY50_CACHE)
    df.columns = [c.strip() for c in df.columns]
    return set(df["Symbol"].astype(str).str.strip().str.upper())


def _score_recent_news_finbert(since_utc: str = "2026-12-09T09:00:00Z") -> int:
    with get_connection() as conn:
        recent = pd.read_sql_query(
            "SELECT id AS event_id, headline FROM events_log WHERE published_at >= ? ORDER BY id;",
            conn,
            params=(since_utc,),
        )
    if recent.empty:
        return 0
    scored = score_finbert(recent)
    return apply_scores_to_db(scored, "finbert_polarity", "finbert_surprise")


def init_morning_forecast() -> None:
    """Refresh Dec 9 EOD + Dec 10 morning news, then freeze Dec 10 predictions."""
    print("1. Scraping fresh RSS news...")
    rss = scrape_rss_feeds()
    print(f"   RSS fetched={rss['total_fetched']}, newly inserted={rss['total_inserted']}")

    print("2. Refreshing recent daily market & macro data (5d)...")
    backfill_macro(period="5d")
    backfill_equities(period="5d", chunk_size=100)

    print("3. Mapping news & scoring recent headlines with FinBERT...")
    map_all_events()
    n_scored = _score_recent_news_finbert("2026-12-09T09:00:00Z")
    print(f"   FinBERT updated {n_scored} recent events.")

    print("4. Rebuilding daily_features...")
    build_daily_features()

    print("5. Generating frozen Dec 10 morning predictions from Dec 9 close + pre-market news...")
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    features = bundle["features"]
    prob_thresh = float(bundle.get("prob_thresh", 0.55))
    nifty50 = _load_nifty50()

    with get_connection() as conn:
        # Use Dec 9 EOD (latest complete trading day before Dec 10)
        base_row = conn.execute(
            "SELECT MAX(date) AS d FROM daily_features WHERE date < ?;",
            (TARGET_DATE,),
        ).fetchone()
        base_date = base_row["d"]

        df = pd.read_sql_query(
            """
            SELECT f.*, i.company_name, i.sector, i.yf_symbol
            FROM daily_features f
            JOIN instruments i ON i.ticker = f.ticker
            WHERE f.date = ?;
            """,
            conn,
            params=(base_date,),
        )

        pre_news = pd.read_sql_query(
            """
            SELECT
                l.ticker,
                SUM(l.polarity * l.impact_weight * l.surprise_score) AS pre_score,
                COUNT(*) AS pre_cnt,
                GROUP_CONCAT(e.headline, ' || ') AS headlines
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE e.published_at > '2026-12-09T10:00:00Z'
              AND e.published_at <= '2026-12-10T03:45:00Z'
            GROUP BY l.ticker;
            """,
            conn,
        )

    df = df.merge(pre_news, on="ticker", how="left")
    df["pre_score"] = df["pre_score"].fillna(0.0)
    df["pre_cnt"] = df["pre_cnt"].fillna(0).astype(int)
    df["headlines"] = df["headlines"].fillna("")

    # Inject Dec 10 pre-market news
    df["news_score_1d"] = df["pre_score"]
    df["news_score_3d"] = df["news_score_3d"] + df["pre_score"]
    df["news_x_sma20"] = df["news_score_7d"] * df["dist_sma20_pct"].fillna(0.0)
    df["news_x_sma50"] = df["news_score_7d"] * df["dist_sma50_pct"].fillna(0.0)
    df["rvol_20d"] = df["rvol_20d"].clip(0.0, 10.0)

    valid = df.dropna(subset=features).copy()
    probs = model.predict_proba(valid[features])
    valid["p_fall"] = probs[:, 0]
    valid["p_neutral"] = probs[:, 1]
    valid["p_rise"] = probs[:, 2]

    # Select Portfolio (all 13) + Top 15 Non-Portfolio Rise candidates + Nifty 50
    port_df = valid[valid["in_portfolio"] == 1].copy()
    top_rise_df = valid[(valid["in_portfolio"] == 0) & (valid["rsi_14"] < 75)].sort_values("p_rise", ascending=False).head(15)
    top_fall_df = valid[(valid["in_portfolio"] == 0)].sort_values("p_fall", ascending=False).head(10)
    n50_df = valid[valid["ticker"].isin(nifty50)].copy()

    selected = pd.concat([port_df, top_rise_df, top_fall_df, n50_df]).drop_duplicates(subset=["ticker"])

    items = []
    for _, r in selected.iterrows():
        p_r = float(r["p_rise"])
        p_f = float(r["p_fall"])
        if p_r >= prob_thresh and p_r > p_f:
            pred = "STRONG_BUY"
        elif p_r >= 0.45 and p_r > p_f:
            pred = "BULLISH"
        elif p_f >= prob_thresh and p_f > p_r:
            pred = "STRONG_SHORT"
        elif p_f >= 0.45 and p_f > p_r:
            pred = "BEARISH"
        else:
            pred = "NEUTRAL"

        items.append(
            {
                "ticker": r["ticker"],
                "yf_symbol": r["yf_symbol"],
                "sector": r["sector"] or "-",
                "in_portfolio": int(r["in_portfolio"]),
                "is_nifty50": 1 if r["ticker"] in nifty50 else 0,
                "is_fno": int(r["is_fno"]),
                "is_top_rise": 1 if r["ticker"] in set(top_rise_df["ticker"]) else 0,
                "base_date": base_date,
                "base_close": round(float(r["close"]), 2),
                "p_rise": round(p_r * 100.0, 1),
                "p_fall": round(p_f * 100.0, 1),
                "pre_news_score": round(float(r["pre_score"]), 2),
                "pre_news_cnt": int(r["pre_cnt"]),
                "headlines": r["headlines"][:250],
                "pred": pred,
            }
        )

    payload = {
        "created_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "target_date": TARGET_DATE,
        "base_date": base_date,
        "prob_thresh": prob_thresh,
        "items": items,
    }
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    FORECAST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved frozen Dec 10 forecast ({len(items)} tickers) -> {FORECAST_PATH}")


def check_live_trend() -> None:
    """Pull live Dec 10 15m prices + breaking news and compare vs frozen forecast."""
    if not FORECAST_PATH.exists():
        raise SystemExit("No dec10_forecast.json found. Run with --init first.")

    forecast = json.loads(FORECAST_PATH.read_text(encoding="utf-8"))
    items = forecast["items"]
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    # Scrape any new breaking headlines quietly
    try:
        rss = scrape_rss_feeds()
        if rss["total_inserted"] > 0:
            map_all_events()
            _score_recent_news_finbert("2026-12-10T03:00:00Z")
    except Exception:
        pass

    yf_syms = [x["yf_symbol"] for x in items]
    raw = yf.download(
        tickers=yf_syms,
        period="2d",
        interval="15m",
        group_by="ticker",
        auto_adjust=False,
        threads=False,
        progress=False,
    )

    live_rows = []
    hits, calls = 0, 0
    port_short_hits, port_short_calls = 0, 0
    rise_hits, rise_calls = 0, 0
    sim_pnl_1qty = 0.0

    for item in items:
        yf_sym = item["yf_symbol"]
        df = raw[yf_sym].copy() if isinstance(raw.columns, pd.MultiIndex) and yf_sym in raw.columns.get_level_values(0) else pd.DataFrame()
        if df.empty or "Close" not in df.columns:
            continue
        df = df.dropna(subset=["Close"])
        if df.empty:
            continue

        idx_ist = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Kolkata")
        df = df.assign(ist_dt=idx_ist, ist_date=idx_ist.strftime("%Y-%m-%d"), ist_time=idx_ist.strftime("%H:%M"))
        today_df = df[df["ist_date"] == TARGET_DATE].sort_values("ist_dt")
        if today_df.empty:
            continue

        open_px = float(today_df["Open"].iloc[0])
        curr_px = float(today_df["Close"].iloc[-1])
        last_bar_time = today_df["ist_time"].iloc[-1]
        base_cls = float(item["base_close"])

        gap_pct = ((open_px / base_cls) - 1.0) * 100.0
        vs_prev_pct = ((curr_px / base_cls) - 1.0) * 100.0
        intraday_pct = ((curr_px / open_px) - 1.0) * 100.0

        pred = item["pred"]
        is_bull = pred in ("BULLISH", "STRONG_BUY")
        is_bear = pred in ("BEARISH", "STRONG_SHORT")

        pnl_1qty = 0.0
        if is_bull or is_bear:
            calls += 1
            hit = (is_bull and vs_prev_pct > 0) or (is_bear and vs_prev_pct < 0)
            if hit:
                hits += 1
            status = "HIT" if hit else "MISS"
            pnl_1qty = (curr_px - open_px) if is_bull else (open_px - curr_px)
            sim_pnl_1qty += pnl_1qty
            if item["in_portfolio"] == 1 and is_bear:
                port_short_calls += 1
                if hit:
                    port_short_hits += 1
            if item["is_top_rise"] == 1 and is_bull:
                rise_calls += 1
                if hit:
                    rise_hits += 1
        else:
            status = "NEUTRAL"

        live_rows.append(
            {
                **item,
                "open_px": round(open_px, 2),
                "curr_px": round(curr_px, 2),
                "last_bar_ist": last_bar_time,
                "gap_pct": round(gap_pct, 2),
                "vs_prev_pct": round(vs_prev_pct, 2),
                "intraday_pct": round(intraday_pct, 2),
                "pnl_1qty": round(pnl_1qty, 2),
                "status": status,
                "times": today_df["ist_time"].tolist(),
                "closes": [round(float(x), 2) for x in today_df["Close"].tolist()],
            }
        )

    hit_rate = round((hits / calls) * 100.0, 1) if calls else 0.0
    snap = {
        "checked_at_ist": now_ist,
        "calls": calls,
        "hits": hits,
        "hit_rate": hit_rate,
        "port_short_hits": f"{port_short_hits}/{port_short_calls}",
        "rise_hits": f"{rise_hits}/{rise_calls}",
        "sim_pnl_1qty": round(sim_pnl_1qty, 2),
    }
    with SNAPSHOTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap) + "\n")

    print(f"\n=== DEC 10 LIVE CHECK @ {now_ist} ===")
    print(f"Overall Accuracy: {hits}/{calls} ({hit_rate}%) | Portfolio Shorts: {port_short_hits}/{port_short_calls} | Top Rise: {rise_hits}/{rise_calls} | 1-Qty Intra PnL: ₹{sim_pnl_1qty:+.2f}")

    print("\n[YOUR PORTFOLIO (13)]")
    for r in sorted([x for x in live_rows if x["in_portfolio"] == 1], key=lambda x: x["p_fall"], reverse=True):
        print(f"  {r['ticker']:11s} | Pred={r['pred']:12s} (P_Fall={r['p_fall']:4.1f}%) | Cls=₹{r['curr_px']:7.2f} ({r['vs_prev_pct']:+5.2f}%) | Intra={r['intraday_pct']:+5.2f}% | {r['status']} (bar {r['last_bar_ist']})")

    print("\n[TOP RISE CANDIDATES (Non-Portfolio)]")
    for r in sorted([x for x in live_rows if x["is_top_rise"] == 1], key=lambda x: x["p_rise"], reverse=True)[:10]:
        print(f"  {r['ticker']:11s} | Pred={r['pred']:12s} (P_Rise={r['p_rise']:4.1f}%) | Cls=₹{r['curr_px']:8.2f} ({r['vs_prev_pct']:+5.2f}%) | Intra={r['intraday_pct']:+5.2f}% | {r['status']} (bar {r['last_bar_ist']})")

    _write_live_html(live_rows, snap)
    print(f"\nLive HTML updated: {HTML_PATH}")


def _write_live_html(rows: list[dict], snap: dict) -> None:
    snap_history = []
    if SNAPSHOTS_PATH.exists():
        snap_history = [json.loads(line) for line in SNAPSHOTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Dec 10 Live Tracker (Frozen Morning Forecast vs 15m Trend)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
    .kpis {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0 18px; }}
    .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 16px; min-width: 165px; }}
    .lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
    .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
    .strip {{ display: flex; gap: 14px; overflow-x: auto; padding-bottom: 14px; }}
    .card {{ min-width: 410px; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px; flex-shrink: 0; }}
    .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
    .HIT {{ background: #14532d; color: #4ade80; }}
    .MISS {{ background: #7f1d1d; color: #f87171; }}
    .NEUTRAL {{ background: #334155; color: #cbd5e1; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 12px; background: #1e293b; }}
    th, td {{ padding: 7px 9px; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ background: #0f172a; color: #94a3b8; }}
  </style>
</head>
<body>
  <h1 style="margin:0 0 4px;">Dec 10, 2026 Live Market Comparison</h1>
  <div style="color:#94a3b8;font-size:13px;">Last checked: <strong>{snap['checked_at_ist']}</strong></div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Directional Hit Rate</div><div class="val">{snap['hits']}/{snap['calls']} ({snap['hit_rate']}%)</div></div>
    <div class="kpi"><div class="lbl">Portfolio Shorts</div><div class="val">{snap['port_short_hits']}</div></div>
    <div class="kpi"><div class="lbl">Top Rise Calls</div><div class="val">{snap['rise_hits']}</div></div>
    <div class="kpi"><div class="lbl">1-Qty Intraday PnL</div><div class="val" style="color:{'#4ade80' if snap['sim_pnl_1qty']>=0 else '#f87171'};">₹{snap['sim_pnl_1qty']:+.2f}</div></div>
  </div>

  <div style="margin-bottom:10px;">
    <button onclick="filterGroup('ALL')">All ({len(rows)})</button>
    <button onclick="filterGroup('PORT')">Portfolio</button>
    <button onclick="filterGroup('RISE')">Top Rise</button>
    <button onclick="filterGroup('N50')">Nifty 50</button>
  </div>
  <div id="strip" class="strip"></div>

  <h3>15-Minute Checkpoint History</h3>
  <table>
    <thead><tr><th>Checked At</th><th>Hit Rate</th><th>Portfolio Shorts</th><th>Top Rise</th><th>1-Qty PnL</th></tr></thead>
    <tbody>
      {"".join(f"<tr><td>{s['checked_at_ist']}</td><td>{s['hits']}/{s['calls']} ({s['hit_rate']}%)</td><td>{s['port_short_hits']}</td><td>{s['rise_hits']}</td><td>₹{s['sim_pnl_1qty']:+.2f}</td></tr>" for s in reversed(snap_history))}
    </tbody>
  </table>

  <script>
    const DATA = {json.dumps(rows)};
    function filterGroup(g) {{
      let filtered = DATA;
      if (g === 'PORT') filtered = DATA.filter(d => d.in_portfolio === 1);
      if (g === 'RISE') filtered = DATA.filter(d => d.is_top_rise === 1);
      if (g === 'N50') filtered = DATA.filter(d => d.is_nifty50 === 1);
      const strip = document.getElementById('strip');
      strip.innerHTML = '';
      filtered.forEach((d, idx) => {{
        const card = document.createElement('div');
        card.className = 'card';
        card.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong>${{d.ticker}} ${{d.in_portfolio ? '★' : ''}}</strong>
            <span class="badge ${{d.status}}">${{d.pred}} &bull; ${{d.status}}</span>
          </div>
          <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">
            Dec9: ₹${{d.base_close}} &rarr; Live: ₹${{d.curr_px}} (<strong>${{d.vs_prev_pct>=0?'+':''}}${{d.vs_prev_pct}}%</strong>) | Intra: ${{d.intraday_pct>=0?'+':''}}${{d.intraday_pct}}%<br/>
            P(Rise)=${{d.p_rise}}% | P(Fall)=${{d.p_fall}}% | Bar=${{d.last_bar_ist}} IST
          </div>
          <div id="p-${{idx}}" style="height:200px;"></div>
        `;
        strip.appendChild(card);
        const col = d.vs_prev_pct >= 0 ? '#4ade80' : '#f87171';
        Plotly.newPlot(`p-${{idx}}`, [
          {{ x: d.times, y: d.closes, type: 'scatter', mode: 'lines+markers', line: {{ color: col, width: 2 }}, marker: {{ size: 4 }} }},
          {{ x: [d.times[0], d.times[d.times.length-1]], y: [d.base_close, d.base_close], type: 'scatter', mode: 'lines', line: {{ color: '#94a3b8', dash: 'dot', width: 1.2 }} }}
        ], {{
          margin: {{ t: 8, r: 8, b: 26, l: 46 }}, paper_bgcolor: '#1e293b', plot_bgcolor: '#0f172a',
          font: {{ color: '#cbd5e1', size: 10 }}, showlegend: false
        }}, {{ displayModeBar: false, responsive: true }});
      }});
    }}
    filterGroup('PORT');
  </script>
</body>
</html>"""
    HTML_PATH.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.init:
        init_morning_forecast()
    if args.check:
        check_live_trend()


if __name__ == "__main__":
    main()
