"""Appendix experiment: forecast the all-items daily series from its own history (past 30 days -> next 7 days).

Run from the project root:   python model/daily_series_experiment.py

Why this exists: item-level lag / rolling features are impossible (a store-product pair appears about once), so the only place a
history-based, multivariate time-series forecast can be tried is the series of ALL items added together, one value per day. This
script builds that series and forecasts every 7-day window of the test period directly (a "direct multi-step" forecast: one model
that is given the step h = 1..7 as an input, so predictions are not fed back into each other).

Inputs of the forecast (all known on the day before the window starts):
  - the last 30 days of average units per transaction (the series itself)
  - the last 7 days of average footfall, marketing spend and holiday share (past covariates)
  - the calendar position of the target day (month, day of year) and the step h (known future)
Target: average units per transaction on each of the next 7 days. The window total = predicted average x the number of transactions
in the window (taken as known, as in rolling_evaluation.py), so the scores are directly comparable with that script's weekly WAPE.

The windows are the same as rolling_evaluation.py (7 days, every 7 days, same test period), and the models are fitted once on the
training period only. Nothing here is tuned.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT_DIR, os.path.join(ROOT_DIR, "src", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.backend.data_modeling import DATE_COL, SEED, TARGET, TEST_FRACTION

PROCESSED_FILE = os.path.join(ROOT_DIR, "data", "processed", "retail_store_inventory_processed.csv")
OUTPUT_DIR = os.path.join(ROOT_DIR, "model", "comparison")
LINE = "─" * 60
LAGS, HORIZON = 30, 7


def daily_series(df):
    """One row per calendar day: transactions, total and average units, average footfall / marketing, share of holiday rows."""
    g = df.groupby(DATE_COL).agg(rows=(TARGET, "size"), units=(TARGET, "sum"), footfall=("Customer_Footfall", "mean"),
                                 marketing=("Marketing_Spend", "mean"), holiday=("Holiday", "mean"))
    g = g.reindex(pd.date_range(g.index.min(), g.index.max()))
    if g["rows"].isna().any():                                              # a day with no transactions: carry the previous values
        g["rows"] = g["rows"].fillna(0)
        g[["footfall", "marketing", "holiday"]] = g[["footfall", "marketing", "holiday"]].ffill()
    g["mean_units"] = (g["units"] / g["rows"].replace(0, np.nan)).ffill()
    return g


def features(g, origin, h):
    """Inputs for forecasting the day origin + h - 1 (h = 1..7) using only days before `origin`."""
    hist = g.loc[:origin - pd.Timedelta(days=1)]
    if len(hist) < LAGS:
        return None
    last = hist.iloc[-LAGS:]
    target_day = origin + pd.Timedelta(days=h - 1)
    f = {f"lag_{i}": v for i, v in enumerate(last["mean_units"].to_numpy()[::-1], start=1)}
    f.update({"mean_7": last["mean_units"].iloc[-7:].mean(), "mean_30": last["mean_units"].mean(),
              "footfall_7": last["footfall"].iloc[-7:].mean(), "marketing_7": last["marketing"].iloc[-7:].mean(),
              "holiday_7": last["holiday"].iloc[-7:].mean(),
              "step": h, "month": target_day.month, "day_of_year": target_day.dayofyear})
    return f


def build(g, origins):
    rows, ys, meta = [], [], []
    for o in origins:
        for h in range(1, HORIZON + 1):
            day = o + pd.Timedelta(days=h - 1)
            f = features(g, o, h)
            if f is None or day not in g.index:
                continue
            rows.append(f), ys.append(g.loc[day, "mean_units"]), meta.append((o, day, g.loc[day, "rows"]))
    return pd.DataFrame(rows), np.asarray(ys), pd.DataFrame(meta, columns=["origin", "day", "rows"])


def wape(a, p):
    return float(np.sum(np.abs(a - p)) / np.sum(np.abs(a)) * 100)


def run_daily_series_experiment(plot=True):
    """Run the experiment: prints the tables, saves daily_series_experiment.csv (and the chart if `plot`), returns the result table."""
    df = pd.read_csv(PROCESSED_FILE, parse_dates=[DATE_COL])
    cutoff = df[DATE_COL].iloc[int(len(df) * (1 - TEST_FRACTION))]              # the same cut as the item-level models
    g = daily_series(df)
    train_days = g.index[g.index < cutoff]
    test_days = g.index[g.index >= cutoff]

    # Training samples: every day as an origin, as long as its whole 7-day window is inside the training period
    train_origins = train_days[: len(train_days) - HORIZON + 1]
    Xtr, ytr, _ = build(g, train_origins)
    # Test windows: the same as rolling_evaluation.py (every 7 days from the first test day, complete windows only)
    starts = pd.date_range(test_days.min(), test_days.max() - pd.Timedelta(days=HORIZON - 1), freq=f"{HORIZON}D")
    Xte, yte, mte = build(g, starts)

    print(LINE)
    print("Appendix: forecasting the all-items daily series from its own history")
    print(f"Series       : {g.index.min().date()} to {g.index.max().date()}  ({len(g)} days, {g['rows'].mean():.1f} transactions/day)")
    print(f"Training     : {len(Xtr):,} samples ({len(train_origins)} origins x {HORIZON} steps), all inside the training period")
    print(f"Test windows : {len(starts)} x {HORIZON} days, {starts.min().date()} to {(starts.max() + pd.Timedelta(days=HORIZON - 1)).date()}")
    print(LINE + "\n")

    models = {
        "Ridge (30-day lags + calendar)": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest (30-day lags + calendar)": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
        "Gradient Boosting (30-day lags + calendar)": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                                    random_state=SEED),
    }
    preds = {name: m.fit(Xtr, ytr).predict(Xte) for name, m in models.items()}

    # Simple baselines that need no model, on the same windows
    train_mean = float(df.loc[df[DATE_COL] < cutoff, TARGET].mean())
    month_mean = df[df[DATE_COL] < cutoff].groupby(df[DATE_COL].dt.month)[TARGET].mean()
    preds["Baseline: training average"] = np.full(len(Xte), train_mean)
    preds["Baseline: average of the last 30 days"] = Xte["mean_30"].to_numpy()
    preds["Baseline: same days last year"] = np.array(
        [g["mean_units"].get(d - pd.Timedelta(days=364), np.nan) for d in mte["day"]])
    preds["Baseline: month-of-year average"] = mte["day"].dt.month.map(month_mean).to_numpy()

    # Window totals = predicted average x transactions in the window
    rows = []
    totals = {}
    for name, p in preds.items():
        w = mte.assign(p=p * mte["rows"], a=yte * mte["rows"]).groupby("origin")[["p", "a"]].sum()
        totals[name] = w
        err = w["p"] - w["a"]
        rows.append({"Method": name, "Window WAPE %": wape(w["a"].to_numpy(), w["p"].to_numpy()),
                     "Window bias %": float(err.sum() / w["a"].sum() * 100),
                     "Worst window error %": float((err.abs() / w["a"]).max() * 100), "Windows": len(w)})
    result = pd.DataFrame(rows).sort_values("Window WAPE %")
    print("Weekly-total accuracy of each method (lower WAPE is better; same 7-day windows for all):")
    print(result.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    # The item-level models of rolling_evaluation.py on the same windows, if that script has been run
    ref_file = os.path.join(OUTPUT_DIR, f"rolling_summary_h{HORIZON}_s{HORIZON}.csv")
    if os.path.exists(ref_file):
        ref = pd.read_csv(ref_file)
        ref = ref[ref["Inputs"] == ("estimated" if "estimated" in set(ref["Inputs"]) else ref["Inputs"].iloc[0])]
        print("\nFor comparison, the item-level models (rolling_evaluation.py, estimated inputs):")
        print(ref.sort_values("Window WAPE %")[["Variant", "Window WAPE %", "Window bias %"]].to_string(
            index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\nReading: a history-based model only helps if it beats 'month-of-year average' (the calendar alone) and the item-level models.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    result.to_csv(os.path.join(OUTPUT_DIR, "daily_series_experiment.csv"), index=False)
    if plot:
        best = result.iloc[0]["Method"]
        fig, ax = plt.subplots(figsize=(11, 3.8))
        ax.plot(totals[best].index, totals[best]["a"], color="black", label="actual total")
        ax.plot(totals[best].index, totals[best]["p"], color="#1f77b4", label=f"{best}")
        lag_best = result[result["Method"].str.contains("lags")].iloc[0]["Method"]
        if lag_best != best:
            ax.plot(totals[lag_best].index, totals[lag_best]["p"], color="#d62728", alpha=0.8, label=f"{lag_best}")
        ax.set_ylabel("Units per 7-day window"), ax.set_title("All-items weekly totals: history-based forecast vs actual"), ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "daily_series_experiment.png"), dpi=130)
        plt.close(fig)
    print(f"\nSaved to {OUTPUT_DIR}:\n  daily_series_experiment.csv" + ("\n  daily_series_experiment.png" if plot else ""))
    return result


def main():
    ap = argparse.ArgumentParser(description="30-day-history forecast of the all-items daily series (appendix experiment)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    run_daily_series_experiment(plot=not args.no_plot)


if __name__ == "__main__":
    main()