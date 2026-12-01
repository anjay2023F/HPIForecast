"""Tune models using only pre-holdout data."""
import json
import os
from dataclasses import replace

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.config import Config
from src.evaluate import get_tuning_rows, walk_forward, score
from src.features import FEATURES
from src.models import BASELINES, get_models
from src.prepare import prepare


GRIDS = {
    "Ridge": {
        "alpha": [0.1, 1.0, 10.0, 100.0]
    },
    "Random Forest": {
        "min_samples_leaf": [5, 10],
        "max_features": [0.5, 1.0],
        "max_depth": [10, None]
    },
    "Gradient Boosting": {
        "learning_rate": [0.03, 0.1],
        "n_estimators": [100, 300],
        "max_depth": [2, 3],
        "subsample": [0.8, 1.0]
    }
}


def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)

    _, _, labeled = prepare(
        cfg, f"{cfg.out_dir}/processed"
    )

    tuning_rows = get_tuning_rows(labeled, cfg)

    assert (
        tuning_rows["t"] + cfg.horizon_q
        < cfg.holdout_start_year * 4
    ).all()

    tuning_cfg = replace(
        cfg,
        last_test_year=cfg.holdout_start_year - 1
    )

    best_params = {}
    best_scores = {}
    results = []

    for name, grid in GRIDS.items():
        best_mae = float("inf")

        for params in ParameterGrid(grid):
            print(f"\nTuning {name}: {params}")

            model = get_models(
                cfg.random_state,
                {name: params}
            )[name]

            predictions = walk_forward(
                tuning_rows,
                tuning_cfg,
                {name: model},
                FEATURES
            )

            metrics = score(
                predictions,
                BASELINES + [name]
            )

            mae = float(
                metrics.loc[
                    metrics["model"] == name, "MAE"
                ].iloc[0]
            )

            results.append({
                "model": name,
                "params": json.dumps(params),
                "MAE": mae
            })

            if mae < best_mae:
                best_mae = mae
                best_params[name] = params
                best_scores[name] = mae

        print(f"Best {name}: {best_params[name]}")
        print(f"Best tuning MAE: {best_mae:.4f}")

    best_ml = min(best_scores, key=best_scores.get)

    frozen = {
        "holdout_start_year": cfg.holdout_start_year,
        "horizon_q": cfg.horizon_q,
        "random_state": cfg.random_state,
        "best_ml": best_ml,
        "best_params": best_params,
        "tuning_mae": best_scores
    }

    with open(f"{cfg.out_dir}/best_params.json", "w") as f:
        json.dump(frozen, f, indent=4)

    pd.DataFrame(results).to_csv(
        f"{cfg.out_dir}/tuning_results.csv",
        index=False
    )

    print(f"\nBest ML model: {best_ml}")
    print("Winning hyperparameters saved.")


if __name__ == "__main__":
    main()