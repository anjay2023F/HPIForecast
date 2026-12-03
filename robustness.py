"""Robustness checks for the frozen holdout results.

1. Seeds: rerun the holdout walk-forward with several random seeds and report the spread.
2. Regime cutoffs: relabel the same predictions with other steady/boom cutoffs.
3. Horizon: 2-quarter target next to the 4-quarter one.
4. Metro level: same checks on FHFA MSA data, plus a data-quality report.

Hyperparameters come from outputs/best_params.json (tuned for 4 quarters, State level)
and are reused as-is for every run, so nothing here is retuned.

    python scripts/robustness.py
    python scripts/robustness.py --skip-metro
    python scripts/robustness.py --synthetic        # smoke test only
"""
import argparse
import contextlib
import io
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluate as ev
from src.config import Config
from src.data import clean, load_raw
from src.features import FEATURES, build_dataset
from src.models import BASELINES, get_models

ML = ["Ridge", "Random Forest", "Gradient Boosting"]
PRED = BASELINES + ML
SEEDED = ["Random Forest", "Gradient Boosting"]


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def to_horizon(annual_pct, h):
    """Turn an annual % growth rate into the % growth over h quarters."""
    return 100 * ((1 + np.asarray(annual_pct, dtype=float) / 100) ** (h / 4) - 1)


def load_panel(raw, cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        panel = clean(raw, cfg)
    return panel, buf.getvalue().strip()


def run(labeled, cfg, params, seed, first, last=None):
    """One walk-forward pass. Baselines are put on the same horizon as the target:
    persistence = last year's growth rate carried over h quarters (same as yoy when h = 4)."""
    h = cfg.horizon_q
    lo, hi = cfg.regime_bounds
    run_cfg = replace(cfg, first_test_year=first, last_test_year=last,
                      regime_bounds=(float(to_horizon(lo, h)), float(to_horizon(hi, h))))
    res = quiet(ev.walk_forward, labeled, run_cfg, get_models(seed, params), FEATURES)
    if h != 4:
        for b in BASELINES:
            res[b] = to_horizon(res[b], h)
    return res


def relabel(res, bounds, h):
    lo, hi = bounds
    cfg = Config(regime_bounds=(float(to_horizon(lo, h)), float(to_horizon(hi, h))))
    return ev.add_regimes(res.drop(columns=["national_actual", "regime"]), cfg)


def spread(df, keys, cols=("MAE", "MAE_vs_persistence_%")):
    agg = df.groupby(keys, observed=True, sort=False)[list(cols)].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.reset_index()


def md_table(df, digits=3):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def quality_report(panel, log, all_rows, labeled, cfg):
    gaps = panel.groupby("place_id")["t"].agg(lambda t: int(t.max() - t.min() + 1 - len(t)))
    start = panel.groupby("place_id")["yr"].min()
    hold = labeled[labeled["yr"] >= cfg.holdout_start_year]
    return {
        "clean_log": log,
        "places_kept": int(panel["place_id"].nunique()),
        "places_with_gaps": int((gaps > 0).sum()),
        "total_missing_quarters": int(gaps.sum()),
        "first_year_median": int(start.median()),
        "first_year_latest": int(start.max()),
        "feature_rows": int(len(all_rows)),
        "labeled_rows": int(len(labeled)),
        "holdout_rows": int(len(hold)),
        "holdout_places": int(hold["place_id"].nunique()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / Config.raw_path))
    ap.add_argument("--params", default=str(ROOT / "outputs/best_params.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/robustness"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--cutoffs", nargs="+", default=["0,7", "0,5", "0,10"],
                    help="decline,boom cutoffs in %% annual national growth; the first is the original")
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 2])
    ap.add_argument("--skip-metro", action="store_true")
    ap.add_argument("--skip-tuning-period", action="store_true",
                    help="skip the 2005-2017 regime check (state, 4 quarters)")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(Path(a.params).read_text())
    params = frozen["best_params"]
    cutoffs = [tuple(float(x) for x in c.split(",")) for c in a.cutoffs]
    base = Config(raw_path=a.data)

    if a.synthetic:
        from src.synthetic import make_synthetic
        path = make_synthetic(str(ROOT / "data/synthetic/hpi_master_synthetic.csv"))
        raw = load_raw(path)
        raw = pd.concat([raw, raw.assign(level="MSA", place_id="m" + raw["place_id"])])
        print("[!] SYNTHETIC DATA: results only show that the script runs.")
    else:
        raw = load_raw(a.data)

    levels = ["State"] + ([] if a.skip_metro else ["MSA"])
    runs, holdout_res, quality = [], {}, {}
    t0 = time.time()
    for level in levels:
        for h in a.horizons:
            cfg = replace(base, level=level, horizon_q=h)
            panel, log = load_panel(raw, cfg)
            all_rows, labeled = quiet(build_dataset, panel, cfg)
            if h == 4:
                quality[level] = quality_report(panel, log, all_rows, labeled, cfg)
            for seed in a.seeds:
                res = run(labeled, cfg, params, seed, cfg.holdout_start_year)
                holdout_res[(level, h, seed)] = res
                sc = ev.score(res, PRED).drop(columns="group")
                sc.insert(0, "seed", seed)
                sc.insert(0, "horizon_q", h)
                sc.insert(0, "level", level)
                runs.append(sc)
                print(f"[robustness] {level:5s} h={h} seed={seed:<4d} done "
                      f"({time.time() - t0:.0f}s elapsed)")

    per_run = pd.concat(runs, ignore_index=True)
    per_run.to_csv(out / "seeds_per_run.csv", index=False)
    seed_summary = spread(per_run, ["level", "horizon_q", "model"])
    seed_summary.to_csv(out / "seeds_summary.csv", index=False)

    # RF vs GB gap per seed (positive = GB has the higher MAE, i.e. RF is better).
    wide = per_run.pivot_table(index=["level", "horizon_q", "seed"], columns="model", values="MAE", sort=False)
    gaps = pd.DataFrame({
        "RF_minus_GB_MAE": wide["Random Forest"] - wide["Gradient Boosting"],
        "RF_vs_GB_%": (1 - wide["Random Forest"] / wide["Gradient Boosting"]) * 100,
    }).reset_index()
    gaps.to_csv(out / "seeds_rf_vs_gb.csv", index=False)

    # Regime cutoffs on the holdout predictions (no refitting needed: regimes are labels only).
    reg_rows = []
    for (level, h, seed), res in holdout_res.items():
        for b in cutoffs:
            sc = ev.score(relabel(res, b, h), PRED, by="regime")
            sc.insert(0, "seed", seed)
            sc.insert(0, "cutoffs", f"{b[0]:g}/{b[1]:g}")
            sc.insert(0, "period", "holdout")
            sc.insert(0, "horizon_q", h)
            sc.insert(0, "level", level)
            reg_rows.append(sc)

    # Same check on the 2005-2017 tuning period, which has decline years. State, 4 quarters only.
    if not a.skip_tuning_period and 4 in a.horizons:
        cfg = replace(base, level="State", horizon_q=4)
        panel, _ = load_panel(raw, cfg)
        _, labeled = quiet(build_dataset, panel, cfg)
        tuning_rows = ev.get_tuning_rows(labeled, cfg)
        for seed in a.seeds:
            res = run(tuning_rows, cfg, params, seed, base.first_test_year, cfg.holdout_start_year - 1)
            for b in cutoffs:
                sc = ev.score(relabel(res, b, 4), PRED, by="regime")
                sc.insert(0, "seed", seed)
                sc.insert(0, "cutoffs", f"{b[0]:g}/{b[1]:g}")
                sc.insert(0, "period", "2005-2017 (tuning)")
                sc.insert(0, "horizon_q", 4)
                sc.insert(0, "level", "State")
                reg_rows.append(sc)
            print(f"[robustness] tuning-period regimes seed={seed} done ({time.time() - t0:.0f}s)")

    regimes = pd.concat(reg_rows, ignore_index=True).rename(columns={"group": "regime"})
    regimes["cutoffs"] = pd.Categorical(regimes["cutoffs"], categories=list(dict.fromkeys(regimes["cutoffs"])))
    regimes.to_csv(out / "regime_cutoffs_per_run.csv", index=False)
    reg_keys = ["level", "horizon_q", "period", "cutoffs", "regime", "model"]
    reg_summary = spread(regimes, reg_keys)
    n = regimes.groupby(reg_keys, observed=True, sort=False)["n"].first().reset_index()
    reg_summary = reg_summary.merge(n, on=reg_keys)
    reg_summary.to_csv(out / "regime_cutoffs_summary.csv", index=False)

    (out / "data_quality.json").write_text(json.dumps(quality, indent=2))
    write_summary(out, a, seed_summary, gaps, reg_summary, quality, frozen)
    print(f"\nDone in {time.time() - t0:.0f}s. Start with {out / 'robustness_summary.md'}")


def write_summary(out, a, seed_summary, gaps, reg_summary, quality, frozen):
    L = ["# Robustness checks", "",
         f"Seeds: {a.seeds}. Hyperparameters frozen from best_params.json "
         f"(tuned at horizon {frozen['horizon_q']}q, State level) and reused for every run. "
         f"Holdout origins from {frozen['holdout_start_year']}. Spread = mean, std, min, max over seeds.",
         "Persistence and historical mean are scaled to the target horizon "
         "(last year's growth rate carried over h quarters), so they equal the original baselines at 4q.", ""]

    L += ["## 1. Seed spread", ""]
    show = seed_summary[["level", "horizon_q", "model", "MAE_mean", "MAE_std", "MAE_min", "MAE_max",
                         "MAE_vs_persistence_%_mean", "MAE_vs_persistence_%_std",
                         "MAE_vs_persistence_%_min", "MAE_vs_persistence_%_max"]]
    show = show.rename(columns=lambda c: c.replace("MAE_vs_persistence_%", "vs_pers%"))
    L += [md_table(show), ""]
    L += ["RF vs GB per seed (RF_vs_GB_% > 0 means RF has lower MAE):", ""]
    for (level, h), g in gaps.groupby(["level", "horizon_q"], sort=False):
        wins = int((g["RF_minus_GB_MAE"] < 0).sum())
        L.append(f"- {level}, {h}q: RF beats GB in {wins}/{len(g)} seeds; "
                 f"RF_vs_GB_% = {g['RF_vs_GB_%'].mean():.2f} ± {g['RF_vs_GB_%'].std():.2f} "
                 f"(range {g['RF_vs_GB_%'].min():.2f} to {g['RF_vs_GB_%'].max():.2f})")
    for (level, h), g in seed_summary.groupby(["level", "horizon_q"], sort=False):
        ml = g[g["model"].isin(ML)]
        if ml["MAE_std"].isna().all():
            continue
        L.append(f"- {level}, {h}q: largest seed std of an ML model's MAE = {ml['MAE_std'].max():.4f}")
    L.append("")

    L += ["## 2. Regime cutoffs (mean MAE over seeds; n = rows in regime)", ""]
    for keys, g in reg_summary.groupby(["level", "horizon_q", "period"], sort=False):
        L.append(f"### {keys[0]}, {keys[1]}q, {keys[2]}")
        L.append("")
        piv = g.pivot_table(index=["cutoffs", "regime", "n"], columns="model",
                            values="MAE_mean", observed=True)[PRED].reset_index()
        order = {"decline": 0, "steady": 1, "boom": 2}
        piv = piv.sort_values(["cutoffs", "regime"],
                              key=lambda c: c.map(order) if c.name == "regime" else c)
        piv["best"] = piv[PRED].idxmin(axis=1)
        piv["best_ML"] = piv[ML].idxmin(axis=1)
        L += [md_table(piv), ""]
    L.append("Cutoffs are decline/boom bounds on annual national growth; at 2q they are scaled to 2q growth.")
    L.append("")

    if quality:
        L += ["## 3. Data quality", ""]
        for level, q in quality.items():
            L.append(f"- **{level}**: {q['clean_log']}")
            L.append(f"  places with internal gaps: {q['places_with_gaps']} "
                     f"({q['total_missing_quarters']} missing quarters); median first year "
                     f"{q['first_year_median']}, latest first year {q['first_year_latest']}; "
                     f"labeled rows {q['labeled_rows']:,}, holdout rows {q['holdout_rows']:,} "
                     f"across {q['holdout_places']} places")
        L.append("")
    (out / "robustness_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
