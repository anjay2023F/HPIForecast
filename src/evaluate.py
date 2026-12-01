"""Time-based (walk-forward) evaluation, metrics, regime and error analysis."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import Config
from .models import BASELINES

def get_tuning_rows(labeled: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Exclude rows whose targets extend into the final holdout."""
    cutoff = cfg.holdout_start_year * 4

    tuning = labeled[
        (labeled["yr"] < cfg.holdout_start_year)
        & (labeled["t"] + cfg.horizon_q < cutoff)
    ].copy()

    return tuning


def walk_forward(labeled: pd.DataFrame, cfg: Config, models: dict, features: list) -> pd.DataFrame:
    """Expanding-window walk-forward. For each test year Y the models are fit only on origins whose
    target was already realised before Y began (t + horizon < first quarter of Y), so no future
    information reaches the training set. Random shuffling is never used."""
    h = cfg.horizon_q
    last = cfg.last_test_year or int(labeled["yr"].max())
    parts = []
    for Y in range(cfg.first_test_year, last + 1):
        test = labeled[labeled["yr"] == Y]
        train = labeled[labeled["t"] + h < Y * 4]
        if test.empty or len(train) < cfg.min_train_rows:
            continue
        part = test[["place_id", "place_name", "t", "yr", "q"]].copy()
        part["actual"] = test["target"].values
        part["Persistence"] = test["yoy"].values
        part["Historical mean"] = test["hist_mean"].values
        for name, model in models.items():
            fitted = clone(model).fit(train[features], train["target"])
            part[name] = fitted.predict(test[features])
        part["n_train"] = len(train)
        parts.append(part)
        print(f"[eval] test year {Y}: train rows {len(train):,}, test rows {len(test):,}")
    if not parts:
        raise ValueError("No test years produced; adjust first_test_year / min_train_rows.")
    res = pd.concat(parts, ignore_index=True)
    return add_regimes(res, cfg)


def add_regimes(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Label each origin quarter by the *realised* market-wide next-year growth (median across places).
    This is an evaluation label only, never a model input."""
    lo, hi = cfg.regime_bounds
    nat = res.groupby("t")["actual"].transform("median")
    res = res.copy()
    res["national_actual"] = nat
    res["regime"] = pd.Categorical(
        np.select([nat < lo, nat > hi], ["decline", "boom"], default="steady"),
        categories=["decline", "steady", "boom"], ordered=True)
    return res


def score(res: pd.DataFrame, pred_cols: list, by=None) -> pd.DataFrame:
    rows = []
    groups = [("all", res)] if by is None else list(res.groupby(by, observed=True))
    for key, g in groups:
        for c in pred_cols:
            e = g[c] - g["actual"]
            rows.append({"group": key, "model": c, "n": len(g), "MAE": e.abs().mean(),
                         "RMSE": float(np.sqrt((e ** 2).mean())), "Bias": e.mean()})
    out = pd.DataFrame(rows)
    base = out[out["model"] == BASELINES[0]].set_index("group")["MAE"]
    out["MAE_vs_persistence_%"] = (1 - out["MAE"] / out["group"].map(base)) * 100
    return out


def worst_places(res: pd.DataFrame, pred_cols: list, top: int = 15) -> pd.DataFrame:
    tbl = pd.DataFrame({c: (res[c] - res["actual"]).abs().groupby(res["place_name"]).mean() for c in pred_cols})
    return tbl.sort_values(pred_cols[-1], ascending=False).head(top)


def largest_errors(res: pd.DataFrame, model: str, top: int = 25) -> pd.DataFrame:
    out = res[["place_name", "yr", "q", "regime", "actual", model]].copy()
    out["error"] = out[model] - out["actual"]
    out["abs_error"] = out["error"].abs()
    return out.nlargest(top, "abs_error").reset_index(drop=True)

def bootstrap_intervals(
    res, pred_cols, n_boot=2000, seed=42
):
    """Estimate MAE confidence intervals using year-block bootstrap."""
    rng = np.random.default_rng(seed)
    years = res["yr"].unique()
    rows = []

    if len(years) < 2:
        raise ValueError("Bootstrap requires multiple test years.")

    for model in pred_cols:
        errors = res[["yr"]].copy()
        errors["abs_error"] = (
            res[model] - res["actual"]
        ).abs()

        grouped = errors.groupby("yr")["abs_error"].agg(
            ["sum", "count"]
        )

        boot_maes = []

        for _ in range(n_boot):
            sampled_years = rng.choice(
                years, size=len(years), replace=True
            )

            sampled = grouped.loc[sampled_years]

            boot_maes.append(
                sampled["sum"].sum()
                / sampled["count"].sum()
            )

        rows.append({
            "model": model,
            "MAE": errors["abs_error"].mean(),
            "CI_lower": np.percentile(boot_maes, 2.5),
            "CI_upper": np.percentile(boot_maes, 97.5)
        })

    return pd.DataFrame(rows)

def score_by_period(res, pred_cols):
    """Score predictions across historical market periods."""
    res = res.copy()

    periods = [
        (2005, 2006, "2005-06"),
        (2007, 2011, "2007-11"),
        (2012, 2019, "2012-19"),
        (2020, 2022, "2020-22"),
        (2023, float("inf"), "2023 onward")
    ]

    tables = []

    for start, end, label in periods:
        subset = res[
            (res["yr"] >= start)
            & (res["yr"] <= end)
        ]

        for phase, group in subset.groupby("phase"):
            if group.empty:
                continue

            metrics = score(group, pred_cols)
            metrics = metrics.drop(columns="group")

            metrics.insert(0, "period", label)
            metrics.insert(1, "phase", phase)
            metrics.insert(2, "first_year", group["yr"].min())
            metrics.insert(3, "last_year", group["yr"].max())

            tables.append(metrics)

    return pd.concat(tables, ignore_index=True)
