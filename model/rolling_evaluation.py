"""Rolling-origin (walk-forward) evaluation of the trained models.

Run from the project root:   python model/rolling_evaluation.py
                             python model/rolling_evaluation.py --horizon 7 --step 7 --inputs both

The test period (the latest 30% of dates) is cut into windows of `--horizon` days, one every `--step` days. For every window the
models' predictions are summed over ALL transactions in it and compared with the actual Units_Sold total, so each window gives one
error figure. The mean over the windows is the performance, and their spread shows how stable it is.

Nothing is re-trained: the saved models are scored on the same held-out rows as before, only grouped differently.

Two input modes (--inputs):
  actual     the real footfall, marketing and holiday flag of each test row (what the saved test scores use; optimistic, because
             these are only known on the day itself)
  estimated  footfall and marketing replaced by the typical value of that calendar day (training period only) and the holiday flag
             blended by that day's holiday probability, exactly as the dashboard's reorder forecast does. Price, discount and
             promotion stay as they are (treated as planned). This is the honest forecasting score.

A seasonal baseline is scored on the same windows: "Month-of-year average (baseline)" predicts, for every row, the average Units_Sold
of that calendar month in the training period. It uses no price, discount, footfall or other input, so a model is only worth its
complexity if it beats it clearly; the lead is printed under the tables.

Caveat: a window total adds up the transactions that exist in the data, so the number and mix of transactions are taken as known.
"""
import argparse
import json
import os
import sys

from pathlib import Path as _Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT_DIR, os.path.join(ROOT_DIR, "src", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.backend.data_modeling import DATE_COL, FEATURES, PREPROCESSOR_FILE, TARGET, TEST_FRACTION, load_model_data

PROCESSED_FILE = os.path.join(ROOT_DIR, "data", "processed", "retail_store_inventory_processed.csv")
MODEL_DIR = os.path.join(ROOT_DIR, "model")


class Variant:
    """One saved model: where its fitted estimator and its results file are (same layout the model scripts write)."""
    def __init__(self, family, version, key, file_stem, results_stem, result_key):
        out = os.path.join(MODEL_DIR, key, "outputs")
        self.family, self.version, self.result_key = family, version, result_key
        self.name = f"{family} ({version})"
        self.file = _Path(os.path.join(out, f"{file_stem}.joblib"))
        self.results_file = os.path.join(out, f"{results_stem}.json")


def _variants():
    out = [Variant("Linear Regression", "Baseline", "linear_regression", "linear_regression_baseline",
                   "linear_regression_baseline_results", "linear_regression")]
    for family, key in (("SVR", "svr"), ("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("MLP", "mlp")):
        out.append(Variant(family, "Default", key, f"{key}_base", f"{key}_base_results", key))
        out.append(Variant(family, "Tuned", key, f"{key}_tuned", f"{key}_tuned_results", key))
    return out


VARIANTS = _variants()     # Linear Regression baseline + 4 algorithms x (default, tuned)

LINE = "─" * 60
OUTPUT_DIR = os.path.join(ROOT_DIR, "model", "comparison")
BASELINE_FAMILY = "Linear Regression"
SEASONAL_NAME = "Month-of-year average (baseline)"


# ─────────────────────────────────────────────
# 1. LOADING
# ─────────────────────────────────────────────
def load_estimator(spec):
    """(predict function, saved results dict or None) for one model variant. predict takes the encoded inputs (as in test.csv)."""
    obj = joblib.load(spec.file)
    names = getattr(obj, "feature_names_in_", None)
    columns = list(names) if names is not None else []
    as_array = not columns and hasattr(obj, "get_booster")      # XGBoost trained on plain arrays has no column names

    def predict(X):
        X = X[columns] if columns else X
        if as_array:
            X = np.asarray(X, dtype=np.float32)
        return np.asarray(obj.predict(X), dtype=float)

    try:
        with open(spec.results_file, encoding="utf-8") as f:
            data = json.load(f)
        saved = data.get(spec.result_key) or next(iter(data.values()), None)
    except (OSError, ValueError):
        saved = None
    return predict, saved


def by_calendar_day(df, col, window):
    """Mean of `col` for every month-day of the year, smoothed over `window` days (wrapping round the year end).
    Same method as the dashboard's seasonal profile."""
    md = df[DATE_COL].dt.strftime("%m-%d")
    days = pd.date_range("2024-01-01", "2024-12-31").strftime("%m-%d")        # a leap year, so 02-29 has a slot
    p = df.groupby(md)[col].mean().reindex(days).interpolate().bfill().ffill()
    pad = window // 2
    wrapped = pd.concat([p.iloc[-pad:], p, p.iloc[:pad]])
    return wrapped.rolling(window, center=True).mean().iloc[pad:-pad].to_dict()


def load_raw_test_rows(meta_test, n_test):
    """The readable (not encoded) test rows, with the calendar profiles built from the TRAINING period only."""
    processed = pd.read_csv(PROCESSED_FILE, parse_dates=[DATE_COL])
    cutoff = processed[DATE_COL].iloc[int(len(processed) * (1 - TEST_FRACTION))]        # the same cut as data_modeling
    train_raw = processed[processed[DATE_COL] < cutoff]
    test_raw = processed[processed[DATE_COL] >= cutoff].reset_index(drop=True)
    if len(test_raw) != n_test or not (test_raw["Transaction_ID"].astype(str).to_numpy() ==
                                       meta_test["Transaction_ID"].astype(str).to_numpy()).all():
        raise ValueError("The processed CSV does not line up with test.csv; re-run `python src/backend/pipeline.py --skip-training`.")
    profiles = {"holiday": by_calendar_day(train_raw, "Holiday", 3),
                "footfall": by_calendar_day(train_raw, "Customer_Footfall", 7),
                "marketing": by_calendar_day(train_raw, "Marketing_Spend", 7)}
    return test_raw, profiles


# ─────────────────────────────────────────────
# 2. PREDICTIONS
# ─────────────────────────────────────────────
def estimated_inputs(test_raw, profiles):
    """Encoded test inputs with footfall / marketing replaced by the typical value of the calendar day, once with Holiday = 0 and once
    with Holiday = 1, plus the probability of a holiday on each row's day."""
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    md = test_raw[DATE_COL].dt.strftime("%m-%d")
    est = test_raw[FEATURES].copy()
    est["Customer_Footfall"] = md.map(profiles["footfall"]).to_numpy()
    est["Marketing_Spend"] = md.map(profiles["marketing"]).to_numpy()
    p_holiday = md.map(profiles["holiday"]).to_numpy(dtype=float)
    return (preprocessor.transform(est.assign(Holiday=0)), preprocessor.transform(est.assign(Holiday=1)), p_holiday)


def predict_rows(predict, mode, X_actual, est):
    """Units predicted for every test row (never below 0)."""
    if mode == "actual":
        return np.clip(predict(X_actual), 0, None)
    X0, X1, p = est
    return np.clip((1 - p) * predict(X0) + p * predict(X1), 0, None)


def month_of_year_prediction(dates):
    """Seasonal baseline, one value per test row: the average Units_Sold of that row's calendar month in the TRAINING period
    (the overall training average for a month the training period does not have)."""
    processed = pd.read_csv(PROCESSED_FILE, parse_dates=[DATE_COL])
    cutoff = processed[DATE_COL].iloc[int(len(processed) * (1 - TEST_FRACTION))]        # the same cut as data_modeling
    train = processed[processed[DATE_COL] < cutoff]
    by_month = train.groupby(train[DATE_COL].dt.month)[TARGET].mean()
    return dates.dt.month.map(by_month).fillna(float(train[TARGET].mean())).to_numpy(dtype=float)


# ─────────────────────────────────────────────
# 3. ROLLING WINDOWS
# ─────────────────────────────────────────────
def make_windows(dates, horizon, step):
    """[start, end) day ranges; only complete windows that fit inside the test period."""
    first, last = dates.min().normalize(), dates.max().normalize()
    starts = pd.date_range(first, last - pd.Timedelta(days=horizon - 1), freq=f"{step}D")
    return [(s, s + pd.Timedelta(days=horizon)) for s in starts]


def wape(actual, pred):
    return float(np.sum(np.abs(actual - pred)) / np.sum(np.abs(actual)) * 100)


def score(y, pred, dates, windows, mean_train, sigma, z):
    """Per-window table and summary figures of one model under one input mode."""
    rolls = []
    for k, (s, e) in enumerate(windows, start=1):
        m = ((dates >= s) & (dates < e)).to_numpy()
        n = int(m.sum())
        actual, predicted = float(y[m].sum()), float(pred[m].sum())
        half = z * sigma * np.sqrt(n) if sigma == sigma else np.nan                 # errors of different rows taken as independent
        rolls.append({"Roll": k, "Start": s.date(), "End": (e - pd.Timedelta(days=1)).date(), "Rows": n, "Actual": actual,
                      "Predicted": predicted, "Naive": mean_train * n, "Low": predicted - half, "High": predicted + half})
    r = pd.DataFrame(rolls)
    err = r["Predicted"] - r["Actual"]
    covered = ((r["Actual"] >= r["Low"]) & (r["Actual"] <= r["High"])).mean() * 100 if r["Low"].notna().all() else np.nan
    inside = ((dates >= windows[0][0]) & (dates < windows[-1][1])).to_numpy()          # the same rows for every figure below
    daily = pd.DataFrame({"d": dates[inside].to_numpy(), "a": y[inside], "p": pred[inside]}).groupby("d").sum()
    summary = {"Rolls": len(r),
               "Row WAPE %": wape(y[inside], pred[inside]),
               "Daily-total WAPE %": wape(daily["a"].to_numpy(), daily["p"].to_numpy()),
               "Window WAPE %": wape(r["Actual"].to_numpy(), r["Predicted"].to_numpy()),
               "Window bias %": float(err.sum() / r["Actual"].sum() * 100),
               "Window RMSE (units)": float(np.sqrt((err ** 2).mean())),
               "Worst window error %": float((err.abs() / r["Actual"]).max() * 100),
               "Naive WAPE %": wape(r["Actual"].to_numpy(), r["Naive"].to_numpy()),
               "Interval coverage %": float(covered)}
    return r, summary


def interval_table(sigma, mean_units, rows_per_day, n_days, level, horizons=(1, 7, 14, 28)):
    """How wide the interval of a window total is, as a share of the expected total, for different horizons."""
    z = norm.ppf((1 + level) / 2)
    rows = []
    for h in horizons:
        n = rows_per_day * h
        rows.append({"Horizon (days)": h, "Rolls available": n_days // h, "Rows per window": round(n),
                     f"{level:.0%} interval (± % of total)": z * sigma / (mean_units * np.sqrt(n)) * 100})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────
def plot_best(rolls_by_mode, title, path, seasonal_by_mode=None):
    fig, axes = plt.subplots(len(rolls_by_mode), 1, figsize=(11, 3.6 * len(rolls_by_mode)), squeeze=False)
    for ax, (mode, r) in zip(axes[:, 0], rolls_by_mode.items()):
        x = pd.to_datetime(r["Start"])
        if r["Low"].notna().all():
            ax.fill_between(x, r["Low"], r["High"], color="#1f77b4", alpha=0.18, label="interval")
        ax.plot(x, r["Predicted"], color="#1f77b4", label="predicted total")
        ax.plot(x, r["Actual"], color="black", label="actual total")
        if seasonal_by_mode is not None:
            s = seasonal_by_mode[mode]
            ax.plot(pd.to_datetime(s["Start"]), s["Predicted"], color="#E8A838", linestyle="--", label="month-of-year average")
        ax.set_title(f"{title} - {mode} inputs"), ax.set_ylabel("Units per window"), ax.grid(alpha=0.3), ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_rolling_evaluation(horizon=7, step=None, inputs="both", level=0.80):
    """Score every saved model on rolling windows of the test period; prints the tables, saves CSVs and a chart, returns the summary.

    Raises ValueError for a bad setting, a test period that is too short or no saved models (so the pipeline can report the stage)."""
    step = step or horizon
    if horizon < 1 or step < 1 or not 0 < level < 1:
        raise ValueError("horizon and step must be at least 1 day and level between 0 and 1.")
    modes = ["actual", "estimated"] if inputs == "both" else [inputs]
    z = float(norm.ppf((1 + level) / 2))

    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    dates, y = meta_test[DATE_COL].reset_index(drop=True), y_test.to_numpy(dtype=float)
    windows = make_windows(dates, horizon, step)
    if not windows:
        raise ValueError(f"The test period ({dates.min().date()} to {dates.max().date()}) is shorter than one {horizon}-day window.")
    mean_train = float(y_train.mean())
    est = None
    if "estimated" in modes:
        test_raw, profiles = load_raw_test_rows(meta_test, len(X_test))
        est = estimated_inputs(test_raw, profiles)

    n_days = int(dates.dt.normalize().nunique())
    print(LINE)
    print("Rolling-origin evaluation")
    print(f"Test period : {dates.min().date()} to {dates.max().date()}  ({n_days} days, {len(y):,} rows)")
    print(f"Windows     : {len(windows)} x {horizon} days, one every {step} days"
          + ("  (no overlap)" if step >= horizon else "  (overlapping, so the windows are not independent)"))
    print(f"Inputs      : {', '.join(modes)}")
    print(LINE + "\n")

    summaries, rolls_all, sigmas = [], [], {}
    for spec in VARIANTS:
        if not spec.file.exists():
            print(f"[skipped] {spec.name}: no saved model at {spec.file}")
            continue
        predict, saved = load_estimator(spec)
        sigma = float((saved or {}).get("cv", {}).get("cv_rmse_mean", np.nan))          # out-of-sample error of one row (training-period CV)
        sigmas[spec.name] = sigma
        for mode in modes:
            pred = predict_rows(predict, mode, X_test, est)
            if mode == "actual" and saved and "test_metrics" in saved:
                saved_rmse = float(saved["test_metrics"]["RMSE"])
                now = float(np.sqrt(np.mean((np.asarray(predict(X_test)) - y) ** 2)))
                if abs(now - saved_rmse) > 1e-3 * max(saved_rmse, 1):
                    print(f"[warning] {spec.name}: test RMSE {now:.3f} differs from the saved {saved_rmse:.3f}; "
                          "the saved results may be from another run.")
            r, s = score(y, pred, dates, windows, mean_train, sigma, z)
            summaries.append({"Variant": spec.name, "Model": spec.family, "Version": spec.version, "Inputs": mode, **s})
            rolls_all.append(r.assign(Variant=spec.name, Inputs=mode))
    if not summaries:
        raise ValueError("No saved models found. Train them first (python src/backend/pipeline.py).")

    # Seasonal baseline on the same windows (it needs no inputs, so the two input modes give the same numbers)
    r_season, s_season = score(y, month_of_year_prediction(dates), dates, windows, mean_train, np.nan, z)
    for mode in modes:
        summaries.append({"Variant": SEASONAL_NAME, "Model": SEASONAL_NAME, "Version": "Baseline", "Inputs": mode, **s_season})
        rolls_all.append(r_season.assign(Variant=SEASONAL_NAME, Inputs=mode))

    summary = pd.DataFrame(summaries)
    rolls = pd.concat(rolls_all, ignore_index=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tag = f"h{horizon}_s{step}"
    summary.to_csv(os.path.join(OUTPUT_DIR, f"rolling_summary_{tag}.csv"), index=False)
    rolls.to_csv(os.path.join(OUTPUT_DIR, f"rolling_windows_{tag}.csv"), index=False)

    show = ["Variant", "Rolls", "Row WAPE %", "Daily-total WAPE %", "Window WAPE %", "Window bias %", "Window RMSE (units)",
            "Worst window error %", "Naive WAPE %", "Interval coverage %"]
    for mode in modes:
        t = summary[summary["Inputs"] == mode].sort_values("Window WAPE %")[show]
        print(f"Inputs: {mode}   (sorted by window WAPE; naive = training mean x rows in the window)")
        print(t.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        print()
    for mode in modes:                                   # how far ahead of the calendar alone is the best model?
        t = summary[summary["Inputs"] == mode]
        season = float(t.loc[t["Model"] == SEASONAL_NAME, "Window WAPE %"].iloc[0])
        top = t[t["Model"] != SEASONAL_NAME].sort_values("Window WAPE %").iloc[0]
        gap = season - float(top["Window WAPE %"])
        print(f"Seasonal check ({mode} inputs): {top['Variant']} {top['Window WAPE %']:.2f}% vs month-of-year average {season:.2f}% "
              f"-> lead {gap:+.2f} points" + (f" ({gap / season:.0%} less error than the calendar alone)." if gap > 0 else "."))
        if gap <= 0:
            print("  No model beats the calendar alone on weekly totals.")
    print()
    print("Row -> daily total -> window total WAPE shows how much of the daily error is random noise that cancels out when added up.")
    print(f"Interval coverage should be close to {level:.0%}; clearly lower means errors on different rows move together, so the\n"
          "dashboard band (which assumes independent errors) is too narrow.\n")

    # Best model: how wide the interval is for different horizons, and a picture of its windows
    ref_mode = "estimated" if "estimated" in modes else modes[0]
    best = summary[(summary["Inputs"] == ref_mode) & (summary["Model"] != SEASONAL_NAME)].sort_values("Window WAPE %").iloc[0]["Variant"]
    if sigmas.get(best) == sigmas.get(best):
        print(LINE)
        print(f"Interval width by horizon ({best}, one-row error {sigmas[best]:.2f} units from cross-validation)")
        print(interval_table(sigmas[best], mean_train, len(y) / n_days, n_days, level)
              .to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
        print("Pick the horizon where this interval is narrow enough to order on; 'Rolls available' is how many windows you can score then.")
        print(LINE + "\n")
    plot_file = os.path.join(OUTPUT_DIR, f"rolling_best_{tag}.png")
    plot_best({m: rolls[(rolls["Variant"] == best) & (rolls["Inputs"] == m)] for m in modes}, best, plot_file,
              {m: rolls[(rolls["Variant"] == SEASONAL_NAME) & (rolls["Inputs"] == m)] for m in modes})
    print(f"Saved to {OUTPUT_DIR}:\n  rolling_summary_{tag}.csv\n  rolling_windows_{tag}.csv\n  rolling_best_{tag}.png")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Rolling-origin evaluation of the saved models")
    ap.add_argument("--horizon", type=int, default=7, help="days per window (default 7, the lead time)")
    ap.add_argument("--step", type=int, default=None, help="days between window starts (default = horizon: windows do not overlap)")
    ap.add_argument("--inputs", choices=["actual", "estimated", "both"], default="both")
    ap.add_argument("--level", type=float, default=0.80, help="coverage level of the interval check (default 0.80)")
    args = ap.parse_args()
    try:
        run_rolling_evaluation(args.horizon, args.step, args.inputs, args.level)
    except ValueError as e:
        raise SystemExit(f"[ERROR] {e}")


if __name__ == "__main__":
    main()