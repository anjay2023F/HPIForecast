"""Model zoo with configurable hyperparameters."""
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINES = ["Persistence", "Historical mean"]


def get_models(seed: int = 42, params: dict | None = None) -> dict:
    params = params or {}

    ridge_params = {
        "alpha": 1.0
    }

    rf_params = {
        "n_estimators": 300,
        "min_samples_leaf": 5,
        "max_features": 0.5,
        "max_depth": None,
        "n_jobs": -1,
        "random_state": seed
    }

    gb_params = {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "max_depth": 3,
        "subsample": 0.8,
        "random_state": seed
    }

    ridge_params.update(params.get("Ridge", {}))
    rf_params.update(params.get("Random Forest", {}))
    gb_params.update(params.get("Gradient Boosting", {}))

    return {
        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(**ridge_params)
        ),
        "Random Forest": RandomForestRegressor(**rf_params),
        "Gradient Boosting": GradientBoostingRegressor(**gb_params)
    }