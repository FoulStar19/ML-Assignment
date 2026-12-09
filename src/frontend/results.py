"""Saved training results (the *_results.json files written by the model scripts) as tables for the dashboard.
Pure functions, no Streamlit."""
import json

import numpy as np
import pandas as pd

from .config import ROLLING_SUMMARY_FILE, ROLLING_WINDOWS_FILE, VARIANTS
from model.evaluation import METRIC_ORDER as METRICS, LOWER_IS_BETTER, METRIC_FORMAT   # defined once, in the model code

# R² is higher-is-better, Bias is best closest to 0; MAPE / WAPE are already in percent

def read_results(spec):
    """The saved results dict of one variant ({train_metrics, test_metrics, best_params?}) or None if not saved yet."""
    if not spec.results_file.exists():
        return None
    try:
        with open(spec.results_file, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data.get(spec.result_key) or next(iter(data.values()), None)


def best_params(spec):
    """Parameters picked by the hyperparameter search ({} for a default model or if nothing was saved)."""
    r = read_results(spec)
    return dict(r.get("best_params", {})) if r else {}


def load_scores(variants=VARIANTS):
    """One row per model variant: test metrics, train R² and the train/test gap, ranked by test RMSE.

    Returns (table, names of the variants that have no saved results yet)."""
    rows, missing = [], []
    for v in variants:
        r = read_results(v)
        if not r or "test_metrics" not in r:
            missing.append(v.name)
            continue
        test, train = r["test_metrics"], r.get("train_metrics", {})
        cv, timing = r.get("cv", {}), r.get("timing", {})      # missing in results saved by an older version of the scripts
        absent = [m for m in METRICS if m not in test]
        if absent:                                  # results file written by an older version of the scripts
            missing.append(f"{v.name} (old results file, no {', '.join(absent)})")
            continue
        rows.append({"Model": v.family, "Version": v.version, "Variant": v.name,
                     **{m: float(test[m]) for m in METRICS},
                     "Train R²": float(train.get("R²", np.nan)), "Train RMSE": float(train.get("RMSE", np.nan)),
                     "CV RMSE": float(cv.get("cv_rmse_mean", np.nan)), "CV std": float(cv.get("cv_rmse_std", np.nan)),
                     "Fit time (s)": float(timing.get("fit_seconds", np.nan)),
                     "Predict (ms/1k rows)": float(timing.get("predict_ms_per_1000", np.nan))})
    if not rows:
        return pd.DataFrame(), missing
    df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    df["R² gap"] = df["Train R²"] - df["R²"]
    return df, missing


def best_in_column(df, metric):
    """Index label of the best row for a metric (lowest error, highest R², Bias closest to 0)."""
    s = df[metric]
    if metric in LOWER_IS_BETTER:
        return s.idxmin()
    if metric == "R²":
        return s.idxmax()
    return s.abs().idxmin()


def rank_table(df):
    """Long table (Variant, Metric, Rank, Value): rank 1 = best for that metric among the rows given."""
    parts = []
    for m in METRICS:
        key = df[m].abs() if m == "Bias" else df[m]
        rank = key.rank(ascending=(m in LOWER_IS_BETTER or m == "Bias"), method="min")
        parts.append(pd.DataFrame({"Variant": df["Variant"], "Metric": m, "Rank": rank.astype(int), "Value": df[m]}))
    return pd.concat(parts, ignore_index=True)


def tuning_effect(df):
    """Change in test RMSE (%) from tuning, per algorithm that has both a default and a tuned model."""
    rows = []
    for family, g in df.groupby("Model"):
        d, t = g[g["Version"] == "Default"], g[g["Version"] == "Tuned"]
        if len(d) and len(t):
            d0, t0 = float(d["RMSE"].iloc[0]), float(t["RMSE"].iloc[0])
            rows.append({"Model": family, "Default RMSE": d0, "Tuned RMSE": t0, "Change": (t0 - d0) / d0 * 100})
    return pd.DataFrame(rows)


def baseline_check(df, baseline_family="Linear Regression"):
    """Every non-baseline model vs the baseline: test RMSE, change in % (negative = better) and whether it beats it."""
    base = df[df["Model"] == baseline_family]
    if base.empty:
        return pd.DataFrame()
    b = float(base["RMSE"].iloc[0])
    rows = [{"Variant": r["Variant"], "Model": r["Model"], "Version": r["Version"], "RMSE": float(r["RMSE"]),
             "Baseline RMSE": b, "Change": (float(r["RMSE"]) - b) / b * 100, "Beats baseline": bool(r["RMSE"] < b)}
            for _, r in df[df["Model"] != baseline_family].iterrows()]
    return pd.DataFrame(rows)


def fmt_value(v):
    """Readable parameter value: (64, 32) / None / 0.01 / relu."""
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(fmt_value(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def load_rolling():
    """(summary, windows) saved by model/rolling_evaluation.py (weekly totals, both input modes), or (None, None) if not run yet."""
    if not (ROLLING_SUMMARY_FILE.exists() and ROLLING_WINDOWS_FILE.exists()):
        return None, None
    try:
        return pd.read_csv(ROLLING_SUMMARY_FILE), pd.read_csv(ROLLING_WINDOWS_FILE, parse_dates=["Start"])
    except (OSError, ValueError):
        return None, None


def suggested_margin(summary, family, inputs="estimated"):
    """(weekly bias %, safety margin %) for the tuned (or baseline) model of `family`, or None.

    Bias = (predicted - actual) / actual over the weekly windows. If it is negative (under-prediction), the margin that cancels
    it is 1 / (1 + bias) - 1; a model that does not under-predict gets 0."""
    if summary is None:
        return None
    rows = summary[(summary["Inputs"] == inputs) & summary["Variant"].isin([f"{family} (Tuned)", f"{family} (Baseline)"])]
    if rows.empty:
        return None
    bias = float(rows["Window bias %"].iloc[0])
    return bias, (int(round((1 / (1 + bias / 100) - 1) * 100)) if bias < 0 else 0)