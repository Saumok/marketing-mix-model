"""ROAS, marginal ROAS and budget reallocation."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def media_sales(model, df: pd.DataFrame, rows: np.ndarray) -> float:
    """Total sales driven by media over the selected rows."""
    contrib = model.contributions(df)
    return float(contrib.loc[rows, model.channels].to_numpy().sum())


def roas_table(model, df: pd.DataFrame, rows: np.ndarray, names: dict) -> pd.DataFrame:
    """ROAS = sales driven by a channel / its spend.
    Marginal ROAS = extra sales from raising that channel's spend by 1%, per extra unit of spend.
    """
    contrib = model.contributions(df)
    out = []
    for c in model.channels:
        spend = df.loc[rows, c].sum()
        sales = contrib.loc[rows, c].sum()
        bumped = df.copy()
        bumped.loc[rows, c] = bumped.loc[rows, c] * 1.01
        extra_sales = model.contributions(bumped).loc[rows, c].sum() - sales
        out.append({
            "Channel": names[c],
            "Spend": spend,
            "SpendShare": spend / df.loc[rows, model.channels].to_numpy().sum(),
            "SalesContribution": sales,
            "ROAS": sales / spend if spend else np.nan,
            "MarginalROAS": extra_sales / (0.01 * spend) if spend else np.nan,
        })
    return pd.DataFrame(out).sort_values("ROAS", ascending=False)


def optimize_budget(model, df: pd.DataFrame, rows: np.ndarray, max_change: float = 0.5):
    """Reallocate the same total spend across channels to maximise media-driven sales.

    Each channel's weekly spend pattern is scaled by a multiplier between
    (1 - max_change) and (1 + max_change); total spend stays fixed.
    """
    channels = model.channels
    base_spend = np.array([df.loc[rows, c].sum() for c in channels])
    total = base_spend.sum()
    base_sales = media_sales(model, df, rows)

    def sales_for(mult):
        trial = df.copy()
        for c, m in zip(channels, mult):
            trial.loc[rows, c] = trial.loc[rows, c] * m
        return media_sales(model, trial, rows)

    cons = [{"type": "eq", "fun": lambda m: (m * base_spend).sum() / total - 1.0}]
    bounds = [(1 - max_change, 1 + max_change)] * len(channels)
    res = minimize(lambda m: -sales_for(m) / base_sales, np.ones(len(channels)),
                   method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 300})
    new_sales = sales_for(res.x)
    plan = pd.DataFrame({"Channel": channels, "CurrentSpend": base_spend,
                         "OptimizedSpend": base_spend * res.x, "Change": res.x - 1})
    return plan, base_sales, new_sales
