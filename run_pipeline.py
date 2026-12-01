"""End-to-end pipeline:  load -> clean -> features -> walk-forward evaluation -> metrics -> plots.

    python run_pipeline.py                       # uses data/raw/hpi_master.csv
    python run_pipeline.py --data path/to.csv --level MSA --first-test-year 2008
    python run_pipeline.py --synthetic           # smoke test on fake data (NOT real results)
"""
import json
import argparse
import os
import sys

import pandas as pd
from sklearn.base import clone

from src import evaluate as ev
from src import plots
from src.config import Config
from src.features import FEATURES
from src.models import BASELINES, get_models
from src.synthetic import make_synthetic
from src.prepare import prepare
from dataclasses import replace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=Config.raw_path)
    ap.add_argument("--synthetic", action="store_true", help="generate fake data to test the pipeline")
    ap.add_argument("--level", default=Config.level)
    ap.add_argument("--flavor", default=Config.hpi_flavor)
    ap.add_argument("--index-col", default=Config.index_col)
    ap.add_argument("--first-test-year", type=int, default=Config.first_test_year)
    ap.add_argument(
        "--holdout-start-year",
        type=int,
        default=Config.holdout_start_year
    )
    ap.add_argument("--out", default=Config.out_dir)
    a = ap.parse_args()

    cfg = Config(
        raw_path=a.data,
        level=a.level,
        hpi_flavor=a.flavor,
        index_col=a.index_col,
        first_test_year=a.first_test_year,
        holdout_start_year=a.holdout_start_year,
        out_dir=a.out
    )
    if a.synthetic:
        cfg.raw_path = make_synthetic("data/synthetic/hpi_master_synthetic.csv")
        cfg.out_dir = a.out if a.out != Config.out_dir else "outputs_synthetic"
        print("[!] SYNTHETIC DATA: results only demonstrate that the pipeline runs.")
    if not os.path.exists(cfg.raw_path):
        sys.exit(f"Data file not found: {cfg.raw_path}\n"
                 "Download the Master HPI CSV from https://www.fhfa.gov/data/hpi/datasets "
                 "(or run scripts/download_data.py) and save it there, or pass --data.")
    os.makedirs(cfg.out_dir, exist_ok=True)

    panel, all_rows, labeled = prepare(cfg, f"{cfg.out_dir}/processed")
    # Load frozen hyperparameters and model selection.
    params_path = f"{cfg.out_dir}/best_params.json"

    if not os.path.exists(params_path):
        sys.exit(
            "Frozen hyperparameters not found. "
            "Run python -m scripts.tune_models first."
        )

    with open(params_path, "r") as f:
        frozen = json.load(f)

    # Verify that tuning and evaluation configurations match.
    for key in ["holdout_start_year", "horizon_q", "random_state"]:
        if frozen[key] != getattr(cfg, key):
            raise ValueError(f"Configuration mismatch: {key}")

    models = get_models(
        cfg.random_state,
        frozen["best_params"]
    )

    pred_cols = BASELINES + list(models)

    # Model selection is frozen before holdout evaluation.
    best_ml = frozen["best_ml"]

    print(f"Frozen best ML model: {best_ml}")
    print(f"Frozen parameters: {frozen['best_params']}")

    # Final holdout evaluation.
    holdout_cfg = replace(
        cfg,
        first_test_year=cfg.holdout_start_year
    )

    res = ev.walk_forward(
        labeled, holdout_cfg, models, FEATURES
    )
    res.to_csv(f"{cfg.out_dir}/predictions.csv", index=False)

    overall = ev.score(res, pred_cols)
    by_regime = ev.score(res, pred_cols, by="regime")
    by_year = ev.score(res, pred_cols, by="yr")
    # Bootstrap confidence intervals on holdout results only.
    bootstrap = ev.bootstrap_intervals(
        res,
        pred_cols,
        n_boot=2000,
        seed=cfg.random_state
    )

    bootstrap.to_csv(
        f"{cfg.out_dir}/bootstrap_intervals.csv",
        index=False
    )

    # Historical tuning-period predictions using frozen settings.
    tuning_rows = ev.get_tuning_rows(labeled, cfg)

    tuning_cfg = replace(
        cfg,
        last_test_year=cfg.holdout_start_year - 1
    )

    tuning_res = ev.walk_forward(
        tuning_rows, tuning_cfg, models, FEATURES
    )

    # Keep tuning and holdout results explicitly separated.
    historical = pd.concat([
        tuning_res.assign(phase="Tuning"),
        res.assign(phase="Holdout")
    ], ignore_index=True)

    by_period = ev.score_by_period(
        historical, pred_cols
    )

    by_period.to_csv(
        f"{cfg.out_dir}/metrics_by_period.csv",
        index=False
    )
    overall.to_csv(f"{cfg.out_dir}/metrics_overall.csv", index=False)
    by_regime.to_csv(f"{cfg.out_dir}/metrics_by_regime.csv", index=False)
    by_year.to_csv(f"{cfg.out_dir}/metrics_by_year.csv", index=False)

    worst = ev.worst_places(res, pred_cols[:1] + [best_ml])
    worst.to_csv(f"{cfg.out_dir}/worst_places.csv")
    ev.largest_errors(res, best_ml).to_csv(f"{cfg.out_dir}/largest_errors.csv", index=False)

    plots.pred_vs_actual(res, pred_cols, cfg.out_dir)
    plots.national_timeseries(res, ["Persistence", best_ml], cfg.out_dir)
    plots.mae_by_year(by_year, pred_cols, cfg.out_dir)
    plots.mae_by_regime(by_regime, pred_cols, cfg.out_dir)
    plots.bootstrap_interval_plot(bootstrap, cfg.out_dir)
    plots.worst_places_plot(worst, pred_cols[:1] + [best_ml], cfg.out_dir)

    # Forecast for the latest available origin using the best ML model trained on all labeled rows.
    latest = all_rows[all_rows["t"] == all_rows["t"].max()]
    final = clone(models[best_ml]).fit(labeled[FEATURES], labeled["target"])
    fc = latest[["place_id", "place_name", "yr", "q"]].copy()
    fc[f"pred_next_{cfg.horizon_q}q_growth_%"] = final.predict(latest[FEATURES])
    fc["persistence_%"] = latest["yoy"].values
    fc.sort_values(fc.columns[-2], ascending=False).to_csv(f"{cfg.out_dir}/latest_forecast.csv", index=False)

    pd.set_option("display.width", 140)
    print("\n=== Overall (walk-forward, test origins "
          f"{res['yr'].min()}-{res['yr'].max()}) ===")
    print(overall.drop(columns="group").round(3).to_string(index=False))
    print("\n=== By realised market regime ===")
    print(by_regime.round(3).to_string(index=False))
    print(f"\nBest ML model selected on tuning data: {best_ml}. "
          f"Outputs in {cfg.out_dir}/")


if __name__ == "__main__":
    main()
