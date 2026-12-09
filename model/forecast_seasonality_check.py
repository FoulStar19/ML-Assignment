"""Does the reorder forecast pick up the seasonal pattern of the data?

Run from the project root:   python model/forecast_seasonality_check.py
                             python model/forecast_seasonality_check.py --model "XGBoost (Tuned)" --category Electronics

The dashboard's reorder forecast (predictor.forecast_daily, the same code the Reorder tab calls) is run for one typical item from two
start dates: 1 October, so the forecast runs into November and December, and 1 March as a control. The history has one seasonal bump,
in November and December (holidays, footfall and marketing are all higher then). If the forecast is working it should rise from
October into November/December when started in October, and stay flat when started in March.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT_DIR, os.path.join(ROOT_DIR, "src", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

import importlib


def find_dashboard_package():
    """Dotted name of the dashboard package (the folder under src/ that holds predictor.py, data.py, results.py and config.py)."""
    src = os.path.join(ROOT_DIR, "src")
    for name in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        folder = os.path.join(src, name)
        if os.path.isdir(folder) and all(os.path.exists(os.path.join(folder, f)) for f in ("predictor.py", "data.py", "results.py", "config.py")):
            return f"src.{name}"
    raise ValueError("Could not find the dashboard folder (the one with predictor.py, data.py, results.py and config.py) under src/.")


data = predictor = read_results = VARIANTS = TARGET = None          # filled in by _load_dashboard()


def _load_dashboard():
    """Import the dashboard modules when the check runs (not on import), so the pipeline can start without them and report a clear error."""
    global data, predictor, read_results, VARIANTS, TARGET
    pkg = find_dashboard_package()
    data = importlib.import_module(f"{pkg}.data")
    predictor = importlib.import_module(f"{pkg}.predictor")
    config = importlib.import_module(f"{pkg}.config")
    read_results = importlib.import_module(f"{pkg}.results").read_results
    VARIANTS, TARGET = config.VARIANTS, config.TARGET
    absent = [name for name, ok in (("predictor.forecast_daily", hasattr(predictor, "forecast_daily")),
                                    ("data.seasonal_profile", hasattr(data, "seasonal_profile"))) if not ok]
    if absent:
        raise ValueError(f"The dashboard package has no {' and no '.join(absent)}, which the reorder forecast needs.")

OUTPUT_DIR = os.path.join(ROOT_DIR, "model", "comparison")
DATE_COL = "Date"
LINE = "─" * 60


def pick_variant(name):
    """The model asked for, or the saved one with the lowest test RMSE."""
    saved = [v for v in VARIANTS if v.model_file.exists()]
    if not saved:
        raise ValueError("No saved models found. Train them first (python src/backend/pipeline.py).")
    if name:
        for v in saved:
            if v.name.lower() == name.lower():
                return v
        raise ValueError(f"No saved model called {name!r}. Available: {', '.join(v.name for v in saved)}")
    def rmse(v):
        r = read_results(v)
        return float(r["test_metrics"]["RMSE"]) if r and "test_metrics" in r else np.inf
    return min(saved, key=rmse)


def typical_values(category, subcategory):
    """Scenario values for a typical item: the item's median price / marketing / footfall, the most common weather and store type."""
    df = data.load_processed()
    lk = data.lookups()
    if category is None:
        category = df["Product_Category"].mode().iloc[0]
    if subcategory is None:
        subcategory = df.loc[df["Product_Category"] == category, "Product_Subcategory"].mode().iloc[0]
    typ = lk["typical"].loc[(category, subcategory)]
    price = float(typ["price"])
    values = {"category": category, "subcategory": subcategory, "unit_price": price,
              "competitor_price": price / float(typ["price_gap"]), "marketing": float(typ["marketing"]),
              "footfall": float(typ["footfall"]), "discount": 0, "promotion": False, "promo_toggle": False, "holiday": False,
              "weather": df["Weather_Condition"].mode().iloc[0], "store_type": df["Store_Type"].mode().iloc[0], "month": 1}
    return values


def run_seasonality_check(model=None, category=None, subcategory=None, n_days=120):
    """Run the check: prints the monthly forecast for both start dates, saves the chart, returns the chart path.

    Raises ValueError if the dashboard code, a saved model or the data is missing (so the pipeline can report it)."""
    _load_dashboard()
    spec = pick_variant(model)
    model = predictor.LoadedModel(spec)
    values = typical_values(category, subcategory)
    profile = data.seasonal_profile()
    year = data.load_processed()[DATE_COL].max().year

    print(LINE)
    print(f"Model : {spec.name}")
    print(f"Item  : {values['category']} / {values['subcategory']}, price {values['unit_price']:,.2f}, no discount, no promotion")
    print(f"Typical conditions: {values['weather']}, {values['store_type']} store; footfall and marketing follow the seasonal profile")
    print(LINE + "\n")

    starts = {"October start": pd.Timestamp(year, 10, 1), "March start (control)": pd.Timestamp(year, 3, 1)}
    fig, axes = plt.subplots(len(starts), 1, figsize=(10, 3.6 * len(starts)))
    for ax, (label, start) in zip(np.atleast_1d(axes), starts.items()):
        pred = predictor.forecast_daily(values, start, n_days, model, profile)
        days = pd.date_range(start, periods=n_days)
        monthly = pd.Series(pred, index=days).groupby(days.to_period("M")).mean()
        print(label)
        print(monthly.round(2).rename(index=str).rename("average forecast units/day").to_frame().to_string())
        first, peak = monthly.iloc[0], monthly.max()
        print(f"  highest month is {peak / first - 1:+.0%} against the first month\n")
        ax.plot(days, pred, color="#1f77b4")
        lo, hi = max(pd.Timestamp(year, 11, 1), days[0]), min(pd.Timestamp(year, 12, 31), days[-1])
        if lo < hi:                                             # shade Nov-Dec only where this forecast actually covers it
            ax.axvspan(lo, hi, color="orange", alpha=0.15, label="Nov-Dec")
        ax.set_title(f"{label}: daily forecast, {spec.name}"), ax.set_ylabel("Units per day"), ax.grid(alpha=0.3)
        if lo < hi:
            ax.legend(loc="upper left")
    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, "forecast_seasonality_check.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)

    # What the data itself says, for the same comparison (all items, average Units_Sold per transaction)
    df = data.load_processed()
    by_month = df.groupby(df[DATE_COL].dt.month)[TARGET].mean()
    print(LINE)
    print("Historical average Units_Sold per transaction (all items, all years):")
    print(f"  Oct {by_month[10]:.1f}   Nov {by_month[11]:.1f} ({by_month[11] / by_month[10] - 1:+.0%})   "
          f"Dec {by_month[12]:.1f} ({by_month[12] / by_month[10] - 1:+.0%})   Mar {by_month[3]:.1f}")
    print("The October-start forecast should rise by a similar proportion in Nov/Dec; the March-start forecast should stay roughly flat.")
    print(f"Chart saved to {out}")
    print(LINE)
    return out


def main():
    ap = argparse.ArgumentParser(description="Check that the reorder forecast reproduces the Nov/Dec season")
    ap.add_argument("--model", default=None, help="model variant name, e.g. 'XGBoost (Tuned)' (default: best saved test RMSE)")
    ap.add_argument("--category", default=None, help="product category (default: the most common one)")
    ap.add_argument("--subcategory", default=None)
    ap.add_argument("--days", type=int, default=120, help="forecast length in days (default 120)")
    args = ap.parse_args()
    try:
        run_seasonality_check(args.model, args.category, args.subcategory, args.days)
    except ValueError as e:
        raise SystemExit(f"[ERROR] {e}")


if __name__ == "__main__":
    main()