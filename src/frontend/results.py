import json

import numpy as np
import pandas as pd

from .config import CV_FOLDS, VARIANTS
from model.evaluation import METRIC_ORDER as METRICS, LOWER_IS_BETTER, METRIC_FORMAT   # defined once, in the model code

# R² is higher-is-better, Bias is best closest to 0; MAPE / WAPE are already in percent

def read_results(spec):
    if not spec.results_file.exists():
        return None
    try:
        with open(spec.results_file, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data.get(spec.result_key) or next(iter(data.values()), None)


def best_params(spec):
    r = read_results(spec)
    return dict(r.get("best_params", {})) if r else {}


def load_scores(variants=VARIANTS):
    rows, missing = [], []
    for v in variants:
        r = read_results(v)
        if not r or "test_metrics" not in r:
            missing.append(v.name)
            continue
        test, train = r["test_metrics"], r.get("train_metrics", {})
        cv, timing = r.get("cv", {}), r.get("timing", {})   # missing in results saved by an older version of the scripts
        absent = [m for m in METRICS if m not in test]
        if absent:                                          # results file written by an older version of the scripts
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
    s = df[metric]
    if metric in LOWER_IS_BETTER:
        return s.idxmin()
    if metric == "R²":
        return s.idxmax()
    return s.abs().idxmin()


def rank_table(df):
    parts = []
    for m in METRICS:
        key = df[m].abs() if m == "Bias" else df[m]
        rank = key.rank(ascending=(m in LOWER_IS_BETTER or m == "Bias"), method="min")
        parts.append(pd.DataFrame({"Variant": df["Variant"], "Metric": m, "Rank": rank.astype(int), "Value": df[m]}))
    return pd.concat(parts, ignore_index=True)


def _noise_pct(row):
    std, mean = row.get("CV std", np.nan), row.get("CV RMSE", np.nan)
    return float(std) / float(mean) * 100 / np.sqrt(CV_FOLDS) if mean and mean == mean and std == std else 0.0


def _verdict(change, noise):
    return "Within noise" if abs(change) < noise else "Better" if change < 0 else "Worse"


def tuning_effect(df):
    rows = []
    for family, g in df.groupby("Model"):
        d, t = g[g["Version"] == "Default"], g[g["Version"] == "Tuned"]
        if len(d) and len(t):
            d0, t0 = float(d["RMSE"].iloc[0]), float(t["RMSE"].iloc[0])
            change, noise = (t0 - d0) / d0 * 100, max(_noise_pct(d.iloc[0]), _noise_pct(t.iloc[0]))
            rows.append({"Model": family, "Default RMSE": d0, "Tuned RMSE": t0, "Change": change, "Noise": noise,
                         "Verdict": _verdict(change, noise)})
    return pd.DataFrame(rows)


def baseline_check(df, baseline_family="Linear Regression"):
    base = df[df["Model"] == baseline_family]
    if base.empty:
        return pd.DataFrame()
    b = float(base["RMSE"].iloc[0])
    base_noise = _noise_pct(base.iloc[0])
    rows = []
    for _, r in df[df["Model"] != baseline_family].iterrows():
        change, noise = (float(r["RMSE"]) - b) / b * 100, max(_noise_pct(r), base_noise)
        rows.append({"Variant": r["Variant"], "Model": r["Model"], "Version": r["Version"], "RMSE": float(r["RMSE"]),
                     "Baseline RMSE": b, "Change": change, "Beats baseline": bool(r["RMSE"] < b),
                     "Noise": noise, "Verdict": _verdict(change, noise)})
    return pd.DataFrame(rows)


def fmt_value(v):
    # Format a value for display in the dashboard (numbers rounded, tuples as "(x, y)", None as "None").
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(fmt_value(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)