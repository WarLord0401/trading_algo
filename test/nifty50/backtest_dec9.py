"""Dec 9, 2026 Out-of-Sample Nifty 50 Test:
- History/Training strictly <= 2026-12-08 (15m bars Dec 1-8 + 5y daily <= Dec 8)
- Feeds Dec 9 pre-market news (2026-12-08 15:30 IST -> 2026-12-09 09:15 IST)
- Predicts Dec 9 movement for all Nifty 50 stocks, compares vs actual Dec 9 15m movement
- Generates an interactive HTML dashboard with frequency selector (15m / 30m / 1H) and horizontal scrolling.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection
from src.ingest.market_data import _clean_float, _clean_int

OUT_DIR = Path(__file__).resolve().parent
NIFTY50_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def fetch_nifty50_tickers() -> list[str]:
    resp = requests.get(NIFTY50_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip() for c in df.columns]
    return sorted(df["Symbol"].astype(str).str.strip().str.upper().unique().tolist())


def refresh_dec1_to_dec9_15m(tickers: list[str], db_path: Path = DEFAULT_DB_PATH) -> int:
    """Pull 10d of 15m bars for Nifty 50 so Dec 1-9 (full Dec 9 09:15-15:30 IST) is complete."""
    yf_syms = [f"{t}.NS" for t in tickers]
    raw = yf.download(
        tickers=yf_syms,
        period="10d",
        interval="15m",
        group_by="ticker",
        auto_adjust=False,
        threads=False,
        progress=False,
    )
    rows = []
    for t, yf_sym in zip(tickers, yf_syms):
        df = raw[yf_sym].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
        if df.empty or "Close" not in df.columns:
            continue
        df = df.dropna(subset=["Close"])
        for idx, r in df.iterrows():
            c = _clean_float(r.get("Close"))
            if c is None:
                continue
            ts = pd.Timestamp(idx)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC")
            rows.append(
                (
                    ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    t,
                    _clean_float(r.get("Open")),
                    _clean_float(r.get("High")),
                    _clean_float(r.get("Low")),
                    c,
                    _clean_int(r.get("Volume")),
                )
            )
    upsert_sql = """
    INSERT INTO intraday_15m (timestamp, ticker, open, high, low, close, volume)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(timestamp, ticker) DO UPDATE SET
        open = excluded.open, high = excluded.high, low = excluded.low,
        close = excluded.close, volume = excluded.volume;
    """
    with get_connection(db_path) as conn:
        conn.executemany(upsert_sql, rows)
    return len(rows)


def run_dec9_test(db_path: Path = DEFAULT_DB_PATH) -> Path:
    print("1. Fetching Nifty 50 constituents...")
    nifty50 = fetch_nifty50_tickers()
    print(f"   Found {len(nifty50)} Nifty 50 stocks.")

    print("2. Refreshing Dec 1-9 15m intraday bars via yfinance...")
    upserted = refresh_dec1_to_dec9_15m(nifty50, db_path)
    print(f"   Upserted {upserted} 15m bars.")

    model_path = PROJECT_ROOT / "models" / "lgbm_daily_swing.joblib"
    print(f"3. Loading saved tuned model (trained <= Dec 2, zero Dec 9 leakage): {model_path.name}...")
    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols = bundle["features"]

    with get_connection(db_path) as conn:
        # Dec 8 EOD features for Nifty 50 + Dec 9 pre-market news (2026-12-08 10:00Z -> 2026-12-09 03:45Z)
        placeholders = ",".join(["?"] * len(nifty50))
        dec8_df = pd.read_sql_query(
            f"SELECT * FROM daily_features WHERE date = '2026-12-08' AND ticker IN ({placeholders});",
            conn,
            params=nifty50,
        )
        premarket_news = pd.read_sql_query(
            f"""
            SELECT
                l.ticker,
                SUM(l.polarity * l.impact_weight * l.surprise_score) AS pre_news_score,
                COUNT(*) AS pre_news_cnt,
                GROUP_CONCAT(e.headline, ' || ') AS headlines
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE l.ticker IN ({placeholders})
              AND e.published_at > '2026-12-08T10:00:00Z'
              AND e.published_at <= '2026-12-09T03:45:00Z'
            GROUP BY l.ticker;
            """,
            conn,
            params=nifty50,
        )

        # Also fetch Dec 1-8 15m momentum (last 15m trend on Dec 8) + actual Dec 9 15m bars
        intra_dec9 = pd.read_sql_query(
            f"""
            SELECT timestamp, ticker, open, high, low, close, volume
            FROM intraday_15m
            WHERE ticker IN ({placeholders})
              AND timestamp >= '2026-12-09T03:45:00Z'
              AND timestamp <= '2026-12-09T10:15:00Z'
            ORDER BY ticker, timestamp;
            """,
            conn,
            params=nifty50,
        )

        # Dec 9 news markers (pre-market + intraday)
        dec9_news_all = pd.read_sql_query(
            f"""
            SELECT e.published_at, l.ticker, l.link_type, l.polarity, e.headline
            FROM event_stock_links l
            JOIN events_log e ON e.id = l.event_id
            WHERE l.ticker IN ({placeholders})
              AND e.published_at > '2026-12-08T10:00:00Z'
              AND e.published_at <= '2026-12-09T10:15:00Z'
            ORDER BY e.published_at;
            """,
            conn,
            params=nifty50,
        )

    # Merge Dec 8 features + Dec 9 pre-market news into prediction input
    pred_df = dec8_df.merge(premarket_news, on="ticker", how="left")
    pred_df["pre_news_score"] = pred_df["pre_news_score"].fillna(0.0)
    pred_df["pre_news_cnt"] = pred_df["pre_news_cnt"].fillna(0).astype(int)
    pred_df["headlines"] = pred_df["headlines"].fillna("")
    # Inject Dec 9 pre-market news into news_score_1d & news_score_3d before predicting
    pred_df["news_score_1d"] = pred_df["pre_news_score"]
    pred_df["news_score_3d"] = pred_df["news_score_3d"] + pred_df["pre_news_score"]
    pred_df["rvol_20d"] = pred_df["rvol_20d"].clip(0.0, 10.0)

    valid = pred_df.dropna(subset=feature_cols).copy()
    probs = model.predict_proba(valid[feature_cols])
    valid["p_fall"] = probs[:, 0]
    valid["p_neutral"] = probs[:, 1]
    valid["p_rise"] = probs[:, 2]
    # Directional score combining Model 2 probabilities + pre-market FinBERT news
    valid["pred_score"] = (valid["p_rise"] - valid["p_fall"]) + (valid["pre_news_score"] * 0.15)

    # Compute actual Dec 9 movement (from Dec 8 close -> Dec 9 close, and Dec 9 intraday open -> close)
    dec9_ts = pd.to_datetime(intra_dec9["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    intra_dec9["ist_time"] = dec9_ts.dt.strftime("%H:%M")

    records_for_html = []
    hits = 0
    calls = 0
    sim_buy_pnl = 0.0
    sim_short_pnl = 0.0
    sim_buys = 0
    sim_shorts = 0

    for _, r in valid.sort_values("p_fall", ascending=False).iterrows():
        t = r["ticker"]
        dec8_close = float(r["close"])
        t_bars = intra_dec9[intra_dec9["ticker"] == t].sort_values("timestamp")
        if t_bars.empty:
            continue

        dec9_open = float(t_bars["open"].iloc[0])
        dec9_close = float(t_bars["close"].iloc[-1])
        actual_full_pct = ((dec9_close / dec8_close) - 1.0) * 100.0
        actual_intra_pct = ((dec9_close / dec9_open) - 1.0) * 100.0

        p_rise_val = float(r["p_rise"])
        p_fall_val = float(r["p_fall"])
        if p_rise_val >= 0.45 and p_rise_val > p_fall_val:
            pred_dir = "BULLISH"
        elif p_fall_val >= 0.45 and p_fall_val > p_rise_val:
            pred_dir = "BEARISH"
        else:
            pred_dir = "NEUTRAL"

        trade_pnl = 0.0
        if pred_dir != "NEUTRAL":
            calls += 1
            is_hit = (pred_dir == "BULLISH" and actual_full_pct > 0) or (pred_dir == "BEARISH" and actual_full_pct < 0)
            if is_hit:
                hits += 1
            status = "HIT" if is_hit else "MISS"
            if pred_dir == "BULLISH":
                sim_buys += 1
                trade_pnl = dec9_close - dec9_open
                sim_buy_pnl += trade_pnl
            else:
                sim_shorts += 1
                trade_pnl = dec9_open - dec9_close
                sim_short_pnl += trade_pnl
        else:
            status = "NEUTRAL"

        t_news = dec9_news_all[dec9_news_all["ticker"] == t]
        news_items = [
            {
                "time": pd.to_datetime(nr["published_at"], utc=True).tz_convert("Asia/Kolkata").strftime("%d-%b %H:%M IST"),
                "type": nr["link_type"],
                "pol": round(float(nr["polarity"]), 2),
                "headline": nr["headline"],
            }
            for _, nr in t_news.head(5).iterrows()
        ]

        records_for_html.append(
            {
                "ticker": t,
                "dec8_close": round(dec8_close, 2),
                "dec9_open": round(dec9_open, 2),
                "dec9_close": round(dec9_close, 2),
                "p_rise": round(p_rise_val * 100, 1),
                "p_fall": round(p_fall_val * 100, 1),
                "pre_news": round(float(r["pre_news_score"]), 2),
                "pred_dir": pred_dir,
                "actual_full_pct": round(actual_full_pct, 2),
                "actual_intra_pct": round(actual_intra_pct, 2),
                "trade_pnl": round(trade_pnl, 2),
                "status": status,
                "times": t_bars["ist_time"].tolist(),
                "closes": [round(float(x), 2) for x in t_bars["close"].tolist()],
                "news": news_items,
            }
        )

    hit_rate = round((hits / calls) * 100.0, 1) if calls else 0.0
    sim_summary = {
        "hits": hits,
        "calls": calls,
        "hit_rate": hit_rate,
        "buys": sim_buys,
        "buy_pnl": round(sim_buy_pnl, 2),
        "shorts": sim_shorts,
        "short_pnl": round(sim_short_pnl, 2),
        "total_pnl": round(sim_buy_pnl + sim_short_pnl, 2),
    }
    print(f"4. Dec 9 High-Conviction Accuracy (P >= 45%): {hits}/{calls} ({hit_rate}%). Simulated 1-Qty PnL: ₹{sim_summary['total_pnl']:+.2f}")

    html_path = OUT_DIR / "dec9_nifty50_backtest.html"
    _write_html_report(html_path, records_for_html, sim_summary)
    print(f"5. Interactive HTML saved to: {html_path}")
    return html_path


def _write_html_report(path: Path, records: list[dict], sim: dict) -> None:
    data_json = json.dumps(records)
    pnl_color = "#4ade80" if sim["total_pnl"] >= 0 else "#f87171"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Nifty 50 — Dec 9, 2026 Prediction vs Actual (15m / 30m / 1H)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
    h1 {{ margin: 0 0 6px; font-size: 22px; }}
    .sub {{ color: #94a3b8; margin-bottom: 14px; font-size: 14px; }}
    .kpi-grid {{ display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 16px; }}
    .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 18px; min-width: 170px; }}
    .kpi-lbl {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
    .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .controls {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 16px; background: #1e293b; padding: 12px 16px; border-radius: 10px; }}
    button {{ background: #334155; color: #e2e8f0; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
    button.active {{ background: #3b82f6; color: #fff; }}
    input {{ background: #0f172a; color: #e2e8f0; border: 1px solid #475569; padding: 7px 12px; border-radius: 6px; }}
    .strip {{ display: flex; gap: 16px; overflow-x: auto; padding-bottom: 16px; scroll-snap-type: x proximity; }}
    .card {{ min-width: 440px; max-width: 440px; background: #1e293b; border-radius: 10px; padding: 14px; border: 1px solid #334155; flex-shrink: 0; scroll-snap-align: start; }}
    .card-hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
    .HIT {{ background: #14532d; color: #4ade80; }}
    .MISS {{ background: #7f1d1d; color: #f87171; }}
    .NEUTRAL {{ background: #334155; color: #cbd5e1; }}
    .meta {{ font-size: 12px; color: #94a3b8; margin-bottom: 8px; line-height: 1.5; }}
    .news-box {{ font-size: 11px; color: #cbd5e1; max-height: 85px; overflow-y: auto; border-top: 1px solid #334155; padding-top: 6px; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 20px; font-size: 13px; background: #1e293b; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ background: #0f172a; color: #94a3b8; position: sticky; top: 0; }}
  </style>
</head>
<body>
  <h1>Nifty 50 Out-of-Sample Test: Dec 9, 2026 (Trained &le; Dec 2)</h1>
  <div class="sub">
    High-conviction threshold: <strong>P(Rise) or P(Fall) &ge; 45%</strong> &bull;
    Shaded band on each chart shows predicted direction zone (green = up, red = down).
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">High-Conviction Accuracy</div>
      <div class="kpi-val">{sim["hits"]}/{sim["calls"]} ({sim["hit_rate"]}%)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Morning Buys (1 Qty)</div>
      <div class="kpi-val">{sim["buys"]} trades (₹{sim["buy_pnl"]:+.2f})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Morning Shorts (1 Qty)</div>
      <div class="kpi-val">{sim["shorts"]} trades (₹{sim["short_pnl"]:+.2f})</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Total Simulated PnL (1 Qty)</div>
      <div class="kpi-val" style="color:{pnl_color};">₹{sim["total_pnl"]:+.2f}</div>
    </div>
  </div>

  <div class="controls">
    <span><strong>Interval:</strong></span>
    <button id="btn-1" class="active" onclick="setFreq(1)">15m</button>
    <button id="btn-2" onclick="setFreq(2)">30m</button>
    <button id="btn-4" onclick="setFreq(4)">1H</button>
    <span style="margin-left:16px;"><strong>Filter:</strong></span>
    <input id="search" type="text" placeholder="Search ticker (e.g. TATASTEEL)..." oninput="renderCards()" />
  </div>

  <div id="strip" class="strip"></div>

  <h2 style="font-size:17px; margin-top:24px;">Full Nifty 50 Comparison Table (Dec 9)</h2>
  <table id="tbl">
    <thead>
      <tr>
        <th>Ticker</th><th>Dec 8 Cls</th><th>Dec 9 Open</th><th>Dec 9 Cls</th><th>Actual %</th>
        <th>Pre-Mkt News</th><th>P(Rise)</th><th>P(Fall)</th><th>Predicted</th><th>1-Qty PnL</th><th>Status</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>

  <script>
    const DATA = {data_json};
    let freqStep = 1;

    function setFreq(step) {{
      freqStep = step;
      document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
      document.getElementById('btn-' + step).classList.add('active');
      renderCards();
    }}

    function resample(times, closes, step) {{
      if (step === 1) return {{ times, closes }};
      const tOut = [], cOut = [];
      for (let i = 0; i < times.length; i += step) {{
        const end = Math.min(i + step - 1, times.length - 1);
        tOut.push(times[end]);
        cOut.push(closes[end]);
      }}
      return {{ times: tOut, closes: cOut }};
    }}

    function renderCards() {{
      const q = document.getElementById('search').value.trim().toUpperCase();
      const strip = document.getElementById('strip');
      strip.innerHTML = '';
      const filtered = DATA.filter(d => !q || d.ticker.includes(q));

      filtered.forEach((d, idx) => {{
        const card = document.createElement('div');
        card.className = 'card';
        const newsHtml = d.news.length
          ? d.news.map(n => `<div>[${{n.time}}] (${{n.type}}, pol=${{n.pol}}) ${{n.headline}}</div>`).join('')
          : '<div>No pre-market/intraday linked news.</div>';
        const pnlTxt = d.pred_dir === 'NEUTRAL' ? '-' : `₹${{d.trade_pnl >= 0 ? '+' : ''}}${{d.trade_pnl}}`;

        card.innerHTML = `
          <div class="card-hdr">
            <strong style="font-size:16px;">${{d.ticker}}</strong>
            <span class="badge ${{d.status}}">${{d.pred_dir}} &bull; ${{d.status}}</span>
          </div>
          <div class="meta">
            Dec8: ₹${{d.dec8_close}} &rarr; Dec9: ₹${{d.dec9_close}} (<strong>${{d.actual_full_pct >= 0 ? '+' : ''}}${{d.actual_full_pct}}%</strong>) |
            1-Qty PnL: <strong>${{pnlTxt}}</strong><br/>
            P(Rise)=${{d.p_rise}}% | P(Fall)=${{d.p_fall}}% | PreNews=${{d.pre_news}}
          </div>
          <div id="plot-${{idx}}" style="height:220px;"></div>
          <div class="news-box">${{newsHtml}}</div>
        `;
        strip.appendChild(card);

        const rs = resample(d.times, d.closes, freqStep);
        const lineColor = d.actual_full_pct >= 0 ? '#4ade80' : '#f87171';
        const t0 = rs.times[0];
        const t1 = rs.times[rs.times.length - 1];

        const traces = [
          {{
            x: rs.times,
            y: rs.closes,
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Actual',
            line: {{ color: lineColor, width: 2 }},
            marker: {{ size: 4 }}
          }},
          {{
            x: [t0, t1],
            y: [d.dec8_close, d.dec8_close],
            type: 'scatter',
            mode: 'lines',
            name: 'Dec 8 Close',
            line: {{ color: '#94a3b8', width: 1.2, dash: 'dot' }}
          }}
        ];

        const shapes = [];
        const annotations = [];
        if (d.pred_dir === 'BULLISH') {{
          shapes.push({{
            type: 'rect', xref: 'x', yref: 'y', x0: t0, x1: t1,
            y0: d.dec8_close, y1: d.dec8_close * 1.015,
            fillcolor: 'rgba(74, 222, 128, 0.14)', line: {{ width: 0 }}
          }});
          annotations.push({{
            x: t1, y: d.dec8_close * 1.012, text: '▲ BULLISH ZONE', showarrow: false,
            font: {{ color: '#4ade80', size: 10 }}, xanchor: 'right'
          }});
        }} else if (d.pred_dir === 'BEARISH') {{
          shapes.push({{
            type: 'rect', xref: 'x', yref: 'y', x0: t0, x1: t1,
            y0: d.dec8_close * 0.985, y1: d.dec8_close,
            fillcolor: 'rgba(248, 113, 113, 0.14)', line: {{ width: 0 }}
          }});
          annotations.push({{
            x: t1, y: d.dec8_close * 0.988, text: '▼ BEARISH ZONE', showarrow: false,
            font: {{ color: '#f87171', size: 10 }}, xanchor: 'right'
          }});
        }}

        Plotly.newPlot(`plot-${{idx}}`, traces, {{
          margin: {{ t: 10, r: 10, b: 30, l: 48 }},
          paper_bgcolor: '#1e293b',
          plot_bgcolor: '#0f172a',
          font: {{ color: '#cbd5e1', size: 10 }},
          showlegend: false,
          shapes,
          annotations,
          xaxis: {{ gridcolor: '#1e293b' }},
          yaxis: {{ gridcolor: '#334155' }}
        }}, {{ displayModeBar: false, responsive: true }});
      }});
    }}

    function renderTable() {{
      const tbody = document.querySelector('#tbl tbody');
      tbody.innerHTML = DATA.map(d => `
        <tr>
          <td><strong>${{d.ticker}}</strong></td>
          <td>₹${{d.dec8_close}}</td>
          <td>₹${{d.dec9_open}}</td>
          <td>₹${{d.dec9_close}}</td>
          <td style="color:${{d.actual_full_pct >= 0 ? '#4ade80' : '#f87171'}}">${{d.actual_full_pct >= 0 ? '+' : ''}}${{d.actual_full_pct}}%</td>
          <td>${{d.pre_news}}</td>
          <td>${{d.p_rise}}%</td>
          <td>${{d.p_fall}}%</td>
          <td>${{d.pred_dir}}</td>
          <td style="color:${{d.trade_pnl >= 0 ? '#4ade80' : '#f87171'}}">${{d.pred_dir === 'NEUTRAL' ? '-' : '₹' + (d.trade_pnl >= 0 ? '+' : '') + d.trade_pnl}}</td>
          <td><span class="badge ${{d.status}}">${{d.status}}</span></td>
        </tr>
      `).join('');
    }}

    renderCards();
    renderTable();
  </script>
</body>
</html>"""
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    run_dec9_test()
