"""Marketing mix model: tune, evaluate on held-out weeks, decompose sales, optimise budget.

Usage:
    python train.py                 # default 1500 tuning trials
    python train.py --trials 300    # faster
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.data import CHANNELS, control_columns, load
from src.model import RidgeMMM, mape, nrmse, r2
from src.optimize import optimize_budget, roas_table

TEST_WEEKS = 42      # last ~20% of weeks, never seen during tuning or training
VALID_WEEKS = 26     # last 26 training weeks, used only for tuning


def ridge_baseline(df, y, cols, train_mask, valid_mask):
    """Plain Ridge regression on raw columns (no adstock, no saturation). Alpha picked on validation."""
    best = None
    fit_mask = train_mask & ~valid_mask
    for alpha in [0.01, 0.1, 1, 3, 10, 30, 100]:
        sc = StandardScaler().fit(df.loc[fit_mask, cols])
        m = Ridge(alpha=alpha).fit(sc.transform(df.loc[fit_mask, cols]), y[fit_mask])
        score = mape(y[valid_mask], m.predict(sc.transform(df.loc[valid_mask, cols])))
        if best is None or score < best[0]:
            best = (score, alpha)
    sc = StandardScaler().fit(df.loc[train_mask, cols])
    m = Ridge(alpha=best[1]).fit(sc.transform(df.loc[train_mask, cols]), y[train_mask])
    return m.predict(sc.transform(df[cols]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = load()
    y = df["sales"].to_numpy(float)
    channels, controls = list(CHANNELS), control_columns(df)
    n = len(df)
    test_mask = np.arange(n) >= n - TEST_WEEKS
    train_mask = ~test_mask
    valid_mask = train_mask & (np.arange(n) >= n - TEST_WEEKS - VALID_WEEKS)
    fit_mask = train_mask & ~valid_mask
    print(f"{n} weeks | train {train_mask.sum()} (tuning-fit {fit_mask.sum()}, validation {valid_mask.sum()}) | test {test_mask.sum()}")

    # ---------- tune adstock / saturation / ridge strength ----------
    def objective(trial):
        params = {c: (trial.suggest_float(f"{c}_decay", 0.0, 0.8),
                      trial.suggest_float(f"{c}_halfsat", 0.1, 1.0),
                      trial.suggest_float(f"{c}_shape", 0.5, 3.0)) for c in channels}
        lam = trial.suggest_float("lambda", 1e-3, 10, log=True)
        m = RidgeMMM(channels, controls, params, lam).fit(df, y, fit_mask)
        return mape(y[valid_mask], m.predict(df)[valid_mask])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)
    bp = study.best_params
    params = {c: (bp[f"{c}_decay"], bp[f"{c}_halfsat"], bp[f"{c}_shape"]) for c in channels}
    lam = bp["lambda"]
    print(f"Best validation MAPE: {study.best_value:.4f}")

    # ---------- evaluate on held-out test weeks ----------
    mmm = RidgeMMM(channels, controls, params, lam).fit(df, y, train_mask)
    pred = mmm.predict(df)
    results = {
        "Controls only (Ridge)": ridge_baseline(df, y, controls, train_mask, valid_mask),
        "Raw spend + controls (Ridge, no transforms)": ridge_baseline(df, y, channels + controls, train_mask, valid_mask),
        "MMM: adstock + saturation (Ridge)": pred,
    }
    rows = []
    for name, p in results.items():
        rows.append({"Model": name,
                     "Train R2": r2(y[train_mask], p[train_mask]),
                     "Test MAPE": mape(y[test_mask], p[test_mask]),
                     "Test NRMSE": nrmse(y[test_mask], p[test_mask])})
    comparison = pd.DataFrame(rows)
    print("\n" + comparison.round(4).to_string(index=False))
    comparison.to_csv(out / "model_comparison.csv", index=False)

    # ---------- final model on all weeks: decomposition, ROAS, budget ----------
    final = RidgeMMM(channels, controls, params, lam).fit(df, y)
    contrib = final.contributions(df)
    last52 = df.index[-52:]
    media_share = 1 - contrib["baseline"].sum() / final.predict(df).sum()
    roas = roas_table(final, df, last52, CHANNELS)
    roas.to_csv(out / "roas_by_channel.csv", index=False)
    print(f"\nMedia-driven share of sales: {media_share:.1%}")
    print(roas[["Channel", "SpendShare", "ROAS", "MarginalROAS"]].round(3).to_string(index=False))

    plan, base_media, new_media = optimize_budget(final, df, last52)
    plan["Channel"] = plan["Channel"].map(CHANNELS)
    plan.to_csv(out / "budget_plan.csv", index=False)
    total_sales_52 = y[-52:].sum()
    lift_media = new_media / base_media - 1
    lift_total = (new_media - base_media) / total_sales_52
    print(f"\nBudget reallocation (same total spend, each channel within +/-50%):")
    print(plan.round(2).to_string(index=False))
    print(f"Media-driven sales lift: {lift_media:.1%} | total sales lift: {lift_total:.2%}")

    summary = {
        "test_mape": comparison.iloc[-1]["Test MAPE"],
        "train_r2": comparison.iloc[-1]["Train R2"],
        "test_nrmse": comparison.iloc[-1]["Test NRMSE"],
        "media_share_of_sales": media_share,
        "media_sales_lift_from_reallocation": lift_media,
        "total_sales_lift_from_reallocation": lift_total,
        "ridge_lambda": lam,
        "adstock_saturation_params": {CHANNELS[c]: dict(zip(["decay", "half_sat", "shape"], v)) for c, v in params.items()},
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    # ---------- charts ----------
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df["wk_strt_dt"], y / 1e6, label="Actual", color="#444444")
    ax.plot(df["wk_strt_dt"], pred / 1e6, label="Model", color="#E07B39")
    ax.axvspan(df["wk_strt_dt"][test_mask].iloc[0], df["wk_strt_dt"].iloc[-1], color="#1F3A5F", alpha=0.08, label="Test weeks")
    ax.set_ylabel("Weekly sales (millions)")
    ax.set_title("Actual vs. predicted weekly sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "actual_vs_predicted.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    r = roas.sort_values("ROAS")
    ax.barh(r["Channel"], r["ROAS"], color="#1F3A5F")
    ax.set_title("ROAS by channel (last 52 weeks)")
    ax.set_xlabel("Sales per unit of spend")
    fig.tight_layout()
    fig.savefig(out / "roas_by_channel.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    p2 = plan.sort_values("Change")
    ax.barh(p2["Channel"], p2["Change"] * 100, color=["#C62828" if v < 0 else "#2E7D32" for v in p2["Change"]])
    ax.set_title("Recommended budget change (same total spend)")
    ax.set_xlabel("% change vs. current spend")
    fig.tight_layout()
    fig.savefig(out / "budget_reallocation.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved results and charts to {out}/")


if __name__ == "__main__":
    main()
