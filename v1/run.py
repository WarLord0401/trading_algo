"""Train, evaluate and record one research run under v1/runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import FEATURES, TARGET_DEFINITION, build_examples, load_snapshot
from .evaluation import fit_candidates, paired_brier_gain, probability_metrics, score_candidates, split_fold

EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_DB = EXPERIMENT.parent / "data" / "market_intel.db"
DEPENDENCIES = ("joblib", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def coverage(rows: pd.DataFrame) -> dict:
    return {
        "rows": len(rows),
        "first_reference_date": rows["date"].min().date().isoformat(),
        "last_reference_date": rows["date"].max().date().isoformat(),
        "last_outcome_date": rows["target_date"].max().date().isoformat(),
    }


def cohort_metrics(rows: pd.DataFrame) -> dict:
    return {
        "equity": probability_metrics(rows[rows["cohort"].eq("equity")]),
        "etf": probability_metrics(rows[rows["cohort"].eq("etf")]),
        "GOLDIETF": probability_metrics(rows[rows["ticker"].eq("GOLDIETF")]),
    }


def format_score_table(metrics: dict) -> list[str]:
    lines = [
        "| Cohort | Examples | Sessions | Observed up | Historical Brier | Logistic Brier | HGB Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in metrics.items():
        if not result["rows"]:
            lines.append(f"| {name} | 0 | 0 | — | — | — | — |")
            continue
        models = result["models"]
        scores = " | ".join(f"{models[model]['brier']:.6f}" for model in ("historical_rate", "logistic", "hgb"))
        lines.append(
            f"| {name} | {result['rows']:,} | {result['sessions']:,} | "
            f"{result['observed_up_rate']:.2%} | {scores} |"
        )
    return lines


def write_report(path: Path, run: dict) -> None:
    final = run["evaluation_year"]
    gain = run["evaluation_equity_gain_vs_rate"]
    interval = gain["ci_95"]
    if interval[0] > 0:
        conclusion = "The selected model beat the historical up-rate on this retrospective sample."
    elif interval[1] < 0:
        conclusion = "The historical up-rate beat the selected model on this retrospective sample."
    else:
        conclusion = "The test did not distinguish the selected model from the historical up-rate."
    lines = [
        "# Five-session price direction",
        "",
        "Research evaluation of absolute close-to-close price direction. This run is retrospective.",
        "",
        f"Source data through {run['source']['last_session']}. Up means a strictly higher "
        "fifth-session close. Down or flat combines the other outcomes.",
        "",
        "Latest valid price bars by cohort were "
        + ", ".join(f"{cohort} {date}" for cohort, date in run["source"]["last_price_by_cohort"].items())
        + ".",
        "",
        f"**{conclusion}** The model selected on development-year equity Brier score was "
        f"**{run['selected_model']}**. In the {final} equity evaluation its Brier gain over "
        f"the historical up-rate was **{gain['brier_gain']:+.6f}** "
        f"(paired 95% date-block interval {interval[0]:+.6f} to {interval[1]:+.6f}). "
        "Positive gain favors the candidate.",
        "",
        f"## {final} retrospective evaluation",
        "",
        *format_score_table(run["evaluation"]),
        "",
        "Lower Brier score is better. ETF and GOLDIETF rows are research diagnostics. "
        "The classifiers were trained and calibrated on equities. The rate benchmark "
        "uses the calibration window's up-rate for the relevant asset cohort.",
        "",
        "## Development evaluation by year",
        "",
    ]
    for year in run["development_years"]:
        lines.extend([
            f"### {year}",
            "",
            *format_score_table(run["folds"][str(year)]["metrics"]),
            "",
        ])
    lines.extend([
        "## Interpretation",
        "",
        "- Current Nifty 500 metadata is a retrospective membership proxy.",
        "- Trading dates require at least one positive-price, positive-volume source bar. "
        "A ticker's zero-volume bars do not count as observed prices. Historical first-availability "
        "timestamps and price-vendor revisions are unavailable.",
        "- GOLDIETF observations overlap and come from a single instrument. Treat those scores as diagnostic.",
        "- This experiment measures direction probabilities. It does not model fills, costs, expected returns "
        "or trading profitability.",
        "- The evaluation-year model files reproduce the fitted candidates for that fold. "
        "They are research artifacts. See the manifest for data and dependency fingerprints.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(db: Path, output: Path, config: dict) -> None:
    years = config["evaluation_years"]
    if config["horizon_sessions"] != 5 or len(years) < 2 or years != sorted(set(years)):
        raise ValueError("Expected a five-session target and ordered, distinct evaluation years")
    prices, calendar, fingerprint = load_snapshot(db, config["data_through"])
    examples = build_examples(prices, calendar, config["horizon_sessions"])
    source = {
        "input_fingerprint_sha256": fingerprint,
        "first_session": calendar[0].date().isoformat(),
        "last_session": calendar[-1].date().isoformat(),
        "sessions": len(calendar),
        "source_rows": len(prices),
        "tickers_by_cohort": prices.groupby("cohort")["ticker"].nunique().to_dict(),
        "last_price_by_cohort": (
            prices[prices["close"].gt(0) & prices["volume"].gt(0)]
            .groupby("cohort")["date"].max().dt.strftime("%Y-%m-%d").to_dict()
        ),
        "complete_feature_rows": len(examples),
    }
    del prices
    scored_folds = []
    folds = {}
    for year in years:
        train, calibration, test = split_fold(examples, year, config["calibration_months"])
        print(f"{year}: {len(train):,} fit / {len(calibration):,} calibration / {len(test):,} test rows", flush=True)
        bundle = fit_candidates(train, calibration, config)
        scored = score_candidates(bundle, test).assign(evaluation_year=year)
        scored_folds.append(scored)
        folds[str(year)] = {
            "train_equity": coverage(train[train["cohort"].eq("equity")]),
            "calibration_equity": coverage(calibration[calibration["cohort"].eq("equity")]),
            "historical_rates": bundle["historical_rate"],
            "test": coverage(test),
            "metrics": cohort_metrics(scored),
        }
    last_year = years[-1]
    development = pd.concat(scored_folds[:-1], ignore_index=True)
    development_metrics = cohort_metrics(development)
    equity_metrics = development_metrics["equity"]["models"]
    selected = min(("logistic", "hgb"), key=lambda model: equity_metrics[model]["brier"])
    evaluation = scored_folds[-1]
    final_equity = evaluation[evaluation["cohort"].eq("equity")]
    metrics = {
        "source": source,
        "development_years": years[:-1],
        "evaluation_year": last_year,
        "selected_model": selected,
        "selection_metric": "pooled development-year equity Brier score",
        "development": development_metrics,
        "evaluation": folds[str(last_year)]["metrics"],
        "evaluation_equity_gain_vs_rate": paired_brier_gain(
            final_equity, selected, "historical_rate", config,
        ),
        "folds": folds,
    }

    model_dir = output / "models"
    model_dir.mkdir()
    model_hashes = {}
    for name, candidate in bundle["models"].items():
        model_path = model_dir / f"{name}.joblib"
        joblib.dump(
            {
                **candidate, "feature_columns": list(FEATURES),
                "target": TARGET_DEFINITION, "horizon_sessions": config["horizon_sessions"],
                "evaluation_year": last_year, "approved_for_serving": False,
            },
            model_path,
            compress=3,
        )
        model_hashes[model_path.relative_to(output).as_posix()] = hashlib.sha256(model_path.read_bytes()).hexdigest()

    pd.concat(scored_folds, ignore_index=True).to_csv(
        output / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0},
    )
    write_json(output / "metrics.json", metrics)
    write_report(output / "report.md", metrics)
    write_json(output / "manifest.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "retrospective_research",
        "approved_for_serving": False,
        "target": TARGET_DEFINITION,
        "probability_classes": {"0": "down_or_flat", "1": "up"},
        "config": config,
        "feature_columns": list(FEATURES),
        "model_sha256": model_hashes,
        "code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (EXPERIMENT / name for name in ("data.py", "evaluation.py", "run.py"))
        },
        "source": source,
        "evaluation_year": last_year,
        "fit_and_calibration": {
            name: folds[str(last_year)][name] for name in ("train_equity", "calibration_equity")
        },
        "python": sys.version.split()[0],
        "dependencies": {name: version(name) for name in DEPENDENCIES},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_name):
        parser.error("--run-name must use 1–64 letters, digits, underscores or hyphens")
    if not args.db.is_file():
        parser.error(f"Database does not exist: {args.db}")
    config = json.loads((EXPERIMENT / "config.json").read_text(encoding="utf-8"))
    runs = EXPERIMENT / "runs"
    destination = runs / args.run_name
    if destination.exists():
        parser.error(f"Run already exists: {destination}")
    runs.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=runs, prefix=".working-") as working, threadpool_limits(limits=2):
        output = Path(working) / "result"
        output.mkdir()
        run(args.db, output, config)
        output.rename(destination)
    print(f"Completed {destination / 'report.md'}")


if __name__ == "__main__":
    main()
