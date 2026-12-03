"""Why the models fail: Random Forest permutation importance by regime, and bias by regime.

Uses the same frozen hyperparameters and walk-forward as run_pipeline.py:
2005-2017 (tuning period) and the holdout from holdout_start_year.

Permutation importance is out of sample. For each test year the Random Forest is fit
on past rows only (same as walk_forward), then each feature is shuffled inside that
year's decline rows (or steady rows) and the rise in MAE is recorded. Years are
combined weighted by their number of rows.

    python scripts/failure_analysis.py
    python scripts/failure_analysis.py --synthetic      # smoke test only
"""
import argparse
import contextlib
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluate as ev
from src import plots
from src.config import Config
from src.data import clean, load_raw
from src.features import FEATURES, build_dataset
from src.models import BASELINES, get_models

PRED = BASELINES + ["Ridge", "Random Forest", "Gradient Boosting"]
REGIMES = ["decline", "steady", "boom"]
REGIME_COLORS = {"decline": "#c2410c", "steady": "#475569", "boom": "#0f766e"}


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def regime_of(labeled, cfg):
    """Same rule as evaluate.add_regimes: median realised target across places at each origin."""
    lo, hi = cfg.regime_bounds
    nat = labeled.groupby("t")["target"].transform("median")
    return pd.Series(np.select([nat < lo, nat > hi], ["decline", "boom"], default="steady"),
                     index=labeled.index)


def rf_importance(labeled, cfg, rf, first, last, n_repeats, min_rows, seed):
    labeled = labeled.assign(regime=regime_of(labeled, cfg))
    rows = []
    for Y in range(first, last + 1):
        test = labeled[labeled["yr"] == Y]
        train = labeled[labeled["t"] + cfg.horizon_q < Y * 4]
        if test.empty or len(train) < cfg.min_train_rows:
            continue
        fitted = clone(rf).fit(train[FEATURES], train["target"])
        for regime, g in test.groupby("regime"):
            if len(g) < min_rows:
                continue
            pi = permutation_importance(fitted, g[FEATURES], g["target"], n_repeats=n_repeats,
                                        scoring="neg_mean_absolute_error", random_state=seed, n_jobs=1)
            mae = float(np.abs(fitted.predict(g[FEATURES]) - g["target"]).mean())
            for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std):
                rows.append({"yr": Y, "regime": regime, "n": len(g), "base_MAE": mae,
                             "feature": f, "MAE_increase": m, "MAE_increase_std": s})
        print(f"[importance] {Y} done")
    return pd.DataFrame(rows)


def combine(per_year):
    def agg(g):
        w = g["n"]
        return pd.Series({"MAE_increase": np.average(g["MAE_increase"], weights=w),
                          "n_rows": int(w.sum()), "years": int(g["yr"].nunique()),
                          "base_MAE": np.average(g["base_MAE"], weights=w)})
    out = per_year.groupby(["regime", "feature"]).apply(agg, include_groups=False).reset_index()
    pos = out["MAE_increase"].clip(lower=0)
    out["share_%"] = 100 * pos / pos.groupby(out["regime"]).transform("sum")
    out["rank"] = out.groupby("regime")["MAE_increase"].rank(ascending=False).astype(int)
    return out


def importance_plot(imp, out_dir, label):
    have = [r for r in ["decline", "steady"] if r in set(imp["regime"])]
    piv = imp.pivot(index="feature", columns="regime", values="share_%")[have].fillna(0)
    piv = piv.loc[piv.max(axis=1).sort_values().index]
    fig, ax = plots._fig(9, 6)
    y = np.arange(len(piv))
    h = 0.8 / len(have)
    for i, r in enumerate(have):
        n = int(imp.loc[imp["regime"] == r, "n_rows"].iloc[0])
        ax.barh(y - (i - (len(have) - 1) / 2) * h, piv[r], height=h - 0.04,
                color=REGIME_COLORS[r], label=f"{r} (n={n:,})")
    ax.set_yticks(y, piv.index)
    plots._style(ax, "Share of total permutation importance (%)", "",
                 f"Random Forest feature importance by regime, {label}")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=plots.GRID, linewidth=0.8)
    plots._legend(ax, ncol=2)
    return plots._save(fig, out_dir, "rf_importance_by_regime.png")


def md_table(df, digits=2):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / Config.raw_path))
    ap.add_argument("--params", default=str(ROOT / "outputs/best_params.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/failure_analysis"))
    ap.add_argument("--repeats", type=int, default=10, help="shuffles per feature")
    ap.add_argument("--min-rows", type=int, default=20, help="skip year-regime groups smaller than this")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(Path(a.params).read_text())
    cfg = Config(raw_path=a.data)
    if a.synthetic:
        from src.synthetic import make_synthetic
        cfg.raw_path = make_synthetic(str(ROOT / "data/synthetic/hpi_master_synthetic.csv"))
        print("[!] SYNTHETIC DATA: results only show that the script runs.")
    for key in ["holdout_start_year", "horizon_q", "random_state"]:
        if frozen[key] != getattr(cfg, key):
            raise ValueError(f"Configuration mismatch with best_params.json: {key}")

    panel = quiet(clean, load_raw(cfg.raw_path), cfg)
    _, labeled = quiet(build_dataset, panel, cfg)
    models = get_models(cfg.random_state, frozen["best_params"])
    last = int(labeled["yr"].max())
    hold = cfg.holdout_start_year

    # 1) Bias by regime for every model (same runs as run_pipeline.py).
    tuning_rows = ev.get_tuning_rows(labeled, cfg)
    tun = quiet(ev.walk_forward, tuning_rows, replace(cfg, last_test_year=hold - 1), models, FEATURES)
    hol = quiet(ev.walk_forward, labeled, replace(cfg, first_test_year=hold), models, FEATURES)
    print("[bias] walk-forward done")
    parts = []
    for name, res in [(f"{cfg.first_test_year}-{hold - 1} (tuning)", tun),
                      (f"{hold}-{last} (holdout)", hol),
                      ("all years", pd.concat([tun, hol], ignore_index=True))]:
        sc = ev.score(res, PRED, by="regime").rename(columns={"group": "regime"})
        sc.insert(0, "period", name)
        parts.append(sc)
    bias = pd.concat(parts, ignore_index=True)
    bias.to_csv(out / "bias_by_regime_long.csv", index=False)
    bias_tbl = bias.pivot_table(index=["period", "regime", "n"], columns="model", values="Bias",
                                observed=True, sort=False)[PRED].reset_index()
    bias_tbl.to_csv(out / "bias_by_regime.csv", index=False)
    mae_tbl = bias.pivot_table(index=["period", "regime", "n"], columns="model", values="MAE",
                               observed=True, sort=False)[PRED].reset_index()

    # 2) Random Forest permutation importance by regime, all years (declines are mostly pre-holdout).
    rf = models["Random Forest"]
    per_year = rf_importance(labeled, cfg, rf, cfg.first_test_year, last, a.repeats, a.min_rows,
                             cfg.random_state)
    per_year.to_csv(out / "rf_importance_per_year.csv", index=False)
    imp = combine(per_year)
    imp.to_csv(out / "rf_importance_by_regime.csv", index=False)
    importance_plot(imp, out, f"{cfg.first_test_year}-{last}")

    # Summary
    L = ["# Why the models fail", "",
         f"Frozen hyperparameters from best_params.json, seed {cfg.random_state}, regimes by realised "
         f"national next-year growth (decline < {cfg.regime_bounds[0]:g}%, boom > {cfg.regime_bounds[1]:g}%).",
         "", "## Bias by regime (prediction minus actual, percentage points; + = too high)", "",
         md_table(bias_tbl), "", "MAE for the same groups:", "", md_table(mae_tbl), "",
         f"## Random Forest permutation importance by regime ({cfg.first_test_year}-{last})", "",
         "MAE_increase = how much MAE rises (percentage points) when that feature is shuffled. "
         "share_% = that feature's share of the regime's total. Correlated features "
         "(yoy, rel_yoy, nat_yoy, g8/g12/g20) share credit, so one of them can look small "
         "even when the group matters.", ""]
    piv = imp.pivot_table(index="feature", columns="regime", values=["MAE_increase", "share_%", "rank"])
    cols = [(m, r) for r in REGIMES if r in imp["regime"].unique() for m in ["MAE_increase", "share_%", "rank"]]
    piv = piv[cols]
    piv.columns = [f"{r}_{m}" for m, r in cols]
    sort_col = "decline_share_%" if "decline_share_%" in piv else piv.columns[1]
    piv = piv.sort_values(sort_col, ascending=False).reset_index()
    for c in piv.columns:
        if c.endswith("_rank"):
            piv[c] = piv[c].astype("Int64")
    L += [md_table(piv), ""]
    for r in REGIMES:
        g = imp[imp["regime"] == r]
        if g.empty:
            L.append(f"- {r}: no year had at least {a.min_rows} rows in this regime.")
            continue
        top = g.nsmallest(3, "rank")["feature"].tolist()
        L.append(f"- {r}: {int(g['n_rows'].iloc[0]):,} rows over {int(g['years'].iloc[0])} years, "
                 f"RF MAE {g['base_MAE'].iloc[0]:.2f}; top features: {', '.join(top)}")
    L.append("")
    (out / "failure_summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\nDone. Start with {out / 'failure_summary.md'}")


if __name__ == "__main__":
    main()
