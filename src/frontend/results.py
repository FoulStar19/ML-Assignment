"""Saved training results (the *_results.json files written by the model scripts) as tables for the dashboard.
Pure functions, no Streamlit."""
import json

import numpy as np
import pandas as pd

from .config import VARIANTS

METRICS = ["MAE", "MSE", "RMSE", "R²", "MAPE", "WAPE", "MedAE", "Bias"]
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE", "MAPE", "WAPE", "MedAE"}     # R² is higher-is-better, Bias is best closest to 0
METRIC_FORMAT = {"MAE": "{:,.3f}", "MSE": "{:,.2f}", "RMSE": "{:,.3f}", "R²": "{:.4f}", "MAPE": "{:.2f}%",
                 "WAPE": "{:.2f}%", "MedAE": "{:,.3f}", "Bias": "{:+.3f}"}   # MAPE / WAPE are already in percent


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
        absent = [m for m in METRICS if m not in test]
        if absent:                                  # results file written by an older version of the scripts
            missing.append(f"{v.name} (old results file, no {', '.join(absent)})")
            continue
        rows.append({"Model": v.family, "Version": v.version, "Variant": v.name,
                     **{m: float(test[m]) for m in METRICS},
                     "Train R²": float(train.get("R²", np.nan)), "Train RMSE": float(train.get("RMSE", np.nan))})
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


def fmt_value(v):
    """Readable parameter value: (64, 32) / None / 0.01 / relu."""
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(fmt_value(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)