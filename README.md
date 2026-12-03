# Marketing Mix Model & Budget Optimizer

Measures how much each marketing channel actually drives sales, using 4 years of real weekly retail data, and recommends how to split a fixed budget across channels.

## Problem

A retailer spends on TV, search, direct mail, social, display, radio and print, but cannot see which channels really move sales. Last-click attribution ignores offline media and delayed effects. Marketing mix modeling (MMM) uses regression on weekly sales and spend to separate the baseline (seasonality, holidays, economy, store count) from each channel's incremental contribution.

## Data

`data/mmm_weekly.csv`: 209 weeks (Aug 2014 – Jul 2018) of real retail data, published with [sibylhe/mmm_stan](https://github.com/sibylhe/mmm_stan) (MIT license) and also used in the [pymc-marketing](https://github.com/pymc-labs/pymc-marketing) case study.

- Weekly sales
- Spend for 10 paid channels, combined into 8 groups (the smallest channels are merged so each estimate rests on enough spend)
- Controls: consumer sentiment index, gas price, store count, holidays

## Approach

```
weekly spend per channel
   │  geometric adstock      carry-over: part of an ad's effect continues into later weeks
   │  Hill saturation        diminishing returns: each extra unit of spend adds less
   ▼
log(sales) = intercept + Σ β·media + Σ γ·controls      (Ridge regression, β ≥ 0)
   │
   ├─ Optuna tunes adstock decay, saturation and Ridge strength per channel (1,000 trials)
   ├─ evaluation on the last 42 weeks, never used for tuning or fitting
   ├─ decomposition: baseline vs. incremental sales per channel
   ├─ ROAS and marginal ROAS per channel
   └─ SciPy optimizer: same total spend, each channel within ±50%
```

### Key design decisions

- **Ridge regression:** marketing channels are often run together, so their spends are correlated (multicollinearity). The Ridge penalty keeps coefficients stable.
- **Non-negative media coefficients:** advertising should not reduce sales.
- **Log-scale sales:** channel and seasonal effects act as percentages, which suits retail sales.
- **Fourier seasonality and grouped holidays** instead of dozens of one-off dummy columns, to avoid overfitting with only 209 weeks.
- **Time-based split:** tuning uses the 26 weeks before the test period, and the last 42 weeks are held out completely.

## Results

Held-out test period: last 42 weeks.

| Model | Test MAPE | Test NRMSE |
|---|---|---|
| Controls only (no media) | 31.8% | 0.154 |
| Raw spend + controls (no adstock/saturation) | 31.0% | 0.135 |
| **MMM: adstock + saturation** | **29.5%** | 0.145 |

- Media drives about **26%** of sales; the rest is baseline.
- **TV** shows the highest ROAS among the major channels (last 52 weeks), consistent with the original study.
- Charts in `outputs/`: actual vs. predicted, ROAS by channel, recommended budget changes.

### Limitations (honest notes)

- Weekly sales are very noisy (45M to 350M), and promotions or stock levels that drive these swings are not in the data, so error stays high for every model.
- ROAS for small channels is unstable: Digital Audio + Video is about 1% of spend and gets an unrealistic ROAS. Treat it as "needs a test", not a result.
- The budget optimizer's lift depends on those ROAS estimates, so it is a direction to test (for example with geo experiments), not a guaranteed gain.

## How to run

```bash
pip install -r requirements.txt
python train.py               # 1,000 tuning trials, under 1 minute
python train.py --trials 300  # faster
```

## Project structure

```
├── train.py           # tuning, evaluation, decomposition, ROAS, budget optimizer, charts
├── src/
│   ├── data.py        # loading, channel groups, controls, seasonality
│   ├── transforms.py  # adstock and Hill saturation
│   ├── model.py       # Ridge MMM with non-negative media coefficients
│   └── optimize.py    # ROAS, marginal ROAS, budget reallocation
└── data/mmm_weekly.csv
```
