"""Model 1: Dual News Sentiment Scorer (Mode 1: FinBERT vs. Mode 2: Walk-Forward TF-IDF).

Run in terminal to watch live training/scoring progress and side-by-side comparison:
    python -m src.models.news_sentiment --mode compare
    python -m src.models.news_sentiment --mode compare --apply finbert   # or --apply tfidf
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.db.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection

MODELS_DIR = PROJECT_ROOT / "models"


def _load_events_and_links(db_path: Path = DEFAULT_DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    with get_connection(db_path) as conn:
        events_df = pd.read_sql_query(
            "SELECT id AS event_id, published_at, pillar, source, headline, summary FROM events_log ORDER BY id;",
            conn,
        )
        direct_df = pd.read_sql_query(
            """
            SELECT
                l.event_id,
                l.effective_trade_date AS date,
                l.ticker,
                l.polarity AS keyword_polarity,
                f.abnormal_return_1d,
                f.fwd_ret_5d,
                (f.fwd_ret_5d - COALESCE(
                    (SELECT (m2.close / m1.close - 1.0) * 100.0
                     FROM macro_daily m1
                     JOIN macro_daily m2 ON m2.symbol = '^NSEI'
                     WHERE m1.symbol = '^NSEI' AND m1.date = l.effective_trade_date
                       AND m2.date = (SELECT MIN(d.date) FROM daily_features d WHERE d.ticker = l.ticker AND d.date > l.effective_trade_date AND d.fwd_ret_5d IS NOT NULL)
                    ), 0.0)
                ) AS approx_ar5
            FROM event_stock_links l
            JOIN daily_features f
                ON f.date = l.effective_trade_date AND f.ticker = l.ticker
            WHERE l.link_type = 'direct' AND f.fwd_ret_5d IS NOT NULL;
            """,
            conn,
        )
    events_df["text"] = (
        events_df["headline"].fillna("") + " " + events_df["summary"].fillna("")
    ).str.strip()
    return events_df, direct_df


def train_and_score_tfidf(events_df: pd.DataFrame, direct_df: pd.DataFrame) -> pd.DataFrame:
    """Mode 2: Train & tune TF-IDF + LogisticRegression Walk-Forward on direct NSE reactions."""
    print("\n=== MODE 2: TF-IDF + LOGISTIC REGRESSION (NSE REACTION-TRAINED) ===")
    merged = direct_df.merge(events_df[["event_id", "text"]], on="event_id", how="inner")
    merged["year"] = merged["date"].str[:4].astype(int)
    # Binary directional target on Day-1 Abnormal Return (cleanest immediate news reaction)
    merged = merged.dropna(subset=["abnormal_return_1d"]).reset_index(drop=True)
    merged["y"] = (merged["abnormal_return_1d"] > 0.0).astype(int)

    tr_mask = merged["year"] <= 2024
    val_mask = merged["year"] >= 2025

    X_tr_text, y_tr = merged.loc[tr_mask, "text"], merged.loc[tr_mask, "y"]
    X_val_text, y_val = merged.loc[val_mask, "text"], merged.loc[val_mask, "y"]
    print(f"Direct headline samples -> Train (<=2024): {len(X_tr_text)} | Val (>=2025): {len(X_val_text)}")

    best_cfg = None
    best_loss = 999.0
    for ngram, c_val in [((1, 1), 0.5), ((1, 1), 1.0), ((1, 2), 0.5), ((1, 2), 1.0), ((1, 2), 2.0)]:
        vec = TfidfVectorizer(max_features=8000, ngram_range=ngram, stop_words="english", min_df=2)
        X_tr = vec.fit_transform(X_tr_text)
        X_val = vec.transform(X_val_text)
        clf = LogisticRegression(C=c_val, max_iter=500, random_state=42)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_val)
        ll = float(log_loss(y_val, probs))
        acc = float(((probs[:, 1] >= 0.5) == y_val).mean() * 100.0)
        print(f"  [Tune] ngram={ngram}, C={c_val:<3} -> val_logloss={ll:.4f}, val_acc={acc:.1f}%")
        if ll < best_loss:
            best_loss = ll
            best_cfg = (ngram, c_val)

    print(f"Best TF-IDF tuned params: ngram={best_cfg[0]}, C={best_cfg[1]} (val_logloss={best_loss:.4f})")

    # Fit final TF-IDF model on all direct samples and score all 8,345 events
    final_vec = TfidfVectorizer(max_features=8000, ngram_range=best_cfg[0], stop_words="english", min_df=2)
    X_all_direct = final_vec.fit_transform(merged["text"])
    final_clf = LogisticRegression(C=best_cfg[1], max_iter=500, random_state=42)
    final_clf.fit(X_all_direct, merged["y"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": final_vec, "classifier": final_clf, "params": best_cfg}, MODELS_DIR / "news_tfidf.joblib")

    all_probs = final_clf.predict_proba(final_vec.transform(events_df["text"]))[:, 1]
    out = events_df[["event_id"]].copy()
    # Map P(up) in [0..1] -> polarity in [-1..+1]
    out["tfidf_polarity"] = np.round((all_probs - 0.5) * 2.0, 4)
    out["tfidf_surprise"] = np.round(np.abs(out["tfidf_polarity"]) * 0.5 + 0.4, 4)
    return out


def score_finbert(events_df: pd.DataFrame, batch_size: int = 64) -> pd.DataFrame:
    """Mode 1: Score all headlines with pretrained ProsusAI/finbert."""
    print("\n=== MODE 1: PRETRAINED FINBERT (ProsusAI/finbert) ===")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "FinBERT requires 'transformers' and 'torch'. Install with:\n"
            "  .\\venv\\Scripts\\python.exe -m pip install --no-cache-dir transformers torch --index-url https://download.pytorch.org/whl/cpu"
        ) from exc

    model_name = "ProsusAI/finbert"
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    # ProsusAI/finbert label order: 0=positive, 1=negative, 2=neutral
    texts = events_df["headline"].fillna("").tolist()
    total = len(texts)
    polarities: list[float] = []
    surprises: list[float] = []

    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for p_pos, p_neg, _p_neu in probs:
                pol = float(p_pos - p_neg)
                sur = float(max(p_pos, p_neg))
                polarities.append(round(pol, 4))
                surprises.append(round(sur, 4))
            done = min(start + batch_size, total)
            if done % (batch_size * 10) == 0 or done == total:
                print(f"  [FinBERT] Scored {done}/{total} headlines ({done / total * 100:.1f}%)")

    out = events_df[["event_id"]].copy()
    out["finbert_polarity"] = polarities
    out["finbert_surprise"] = surprises
    return out


def evaluate_vs_market(direct_df: pd.DataFrame, scores_df: pd.DataFrame, col_name: str, label: str) -> None:
    """Print Bullish vs Bearish event-study edge on direct company news."""
    m = direct_df.merge(scores_df[["event_id", col_name]], on="event_id", how="inner")
    bull = m[m[col_name] > 0.15]["abnormal_return_1d"].dropna()
    bear = m[m[col_name] < -0.15]["abnormal_return_1d"].dropna()

    def _fmt(s: pd.Series, expected_sign: int) -> str:
        if len(s) < 5:
            return f"N={len(s)}"
        mean = float(s.mean())
        std = float(s.std(ddof=1))
        t = mean / (std / math.sqrt(len(s))) if std > 0 else 0.0
        win = float(((s > 0) if expected_sign > 0 else (s < 0)).mean() * 100.0)
        return f"N={len(s):4d} | AR1d={mean:+.3f}% | Win={win:.1f}% | t={t:+.2f}"

    print(f"  {label:18s} -> Bullish: [{_fmt(bull, 1)}] | Bearish: [{_fmt(bear, -1)}]")


def apply_scores_to_db(scores_df: pd.DataFrame, pol_col: str, sur_col: str, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Update event_stock_links polarity & surprise_score from chosen NLP model."""
    rows = [
        (float(r[pol_col]), float(r[sur_col]), int(r["event_id"]))
        for _, r in scores_df.iterrows()
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            "UPDATE event_stock_links SET polarity = ?, surprise_score = ? WHERE event_id = ?;",
            rows,
        )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Model 1: Dual News Sentiment (FinBERT vs TF-IDF).")
    parser.add_argument("--mode", choices=["finbert", "tfidf", "compare"], default="compare")
    parser.add_argument("--apply", choices=["finbert", "tfidf"], default=None, help="Write chosen model scores into event_stock_links")
    args = parser.parse_args()

    events_df, direct_df = _load_events_and_links()
    merged_scores = events_df[["event_id"]].copy()

    if args.mode in ("tfidf", "compare"):
        tfidf_df = train_and_score_tfidf(events_df, direct_df)
        merged_scores = merged_scores.merge(tfidf_df, on="event_id", how="left")

    if args.mode in ("finbert", "compare"):
        finbert_df = score_finbert(events_df)
        merged_scores = merged_scores.merge(finbert_df, on="event_id", how="left")

    print("\n=== SIDE-BY-SIDE COMPARISON ON DIRECT NSE COMPANY NEWS ===")
    evaluate_vs_market(direct_df, direct_df.assign(kw=direct_df["keyword_polarity"]), "kw", "Keyword Baseline")
    if "tfidf_polarity" in merged_scores.columns:
        evaluate_vs_market(direct_df, merged_scores, "tfidf_polarity", "Mode 2: TF-IDF")
    if "finbert_polarity" in merged_scores.columns:
        evaluate_vs_market(direct_df, merged_scores, "finbert_polarity", "Mode 1: FinBERT")

    if args.apply == "finbert" and "finbert_polarity" in merged_scores.columns:
        n = apply_scores_to_db(merged_scores, "finbert_polarity", "finbert_surprise")
        print(f"\nApplied FinBERT scores to {n} events in event_stock_links. Now re-run build_features & train_lgbm!")
    elif args.apply == "tfidf" and "tfidf_polarity" in merged_scores.columns:
        n = apply_scores_to_db(merged_scores, "tfidf_polarity", "tfidf_surprise")
        print(f"\nApplied TF-IDF scores to {n} events in event_stock_links. Now re-run build_features & train_lgbm!")


if __name__ == "__main__":
    main()
