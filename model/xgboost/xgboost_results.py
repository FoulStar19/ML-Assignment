import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
ROOT_DIR = HERE.parents[1]
if str(ROOT_DIR / "src" / "backend") not in sys.path:        # so predict_units can import data_modeling
    sys.path.insert(0, str(ROOT_DIR / "src" / "backend"))

METRIC_LABELS = {"mae": "MAE", "mse": "MSE", "rmse": "RMSE", "r2": "R²", "wape": "WAPE", "bias": "Bias"}


def _need(name: str) -> Path:
    path = OUT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python model/xgboost/xgboost_model.py")
    return path


# ─────────────────────────────────────────────
# 1. RESULT TABLES
# ─────────────────────────────────────────────
def load_metrics() -> dict:
    return json.loads(_need("metrics.json").read_text())


def load_best_params() -> dict:
    return json.loads(_need("best_params.json").read_text())


def load_param_changes() -> pd.DataFrame:
    """Default value vs tuned value of each setting the search changed."""
    return pd.read_csv(_need("param_changes.csv"))


def load_predictions() -> pd.DataFrame:
    """Test predictions: pred_default (before), pred_tuned (after), pred_ensemble, next to the actual Units_Sold."""
    return pd.read_csv(_need("predictions.csv"), parse_dates=["Date"])


def load_worst_predictions() -> pd.DataFrame:
    return pd.read_csv(_need("worst_predictions.csv"))


def load_feature_importance() -> pd.DataFrame:
    """Gain importance per input: default_gain and tuned_gain."""
    return pd.read_csv(_need("feature_importance.csv"), index_col="feature")


def load_segment_errors() -> pd.DataFrame:
    """Error by actual demand quarter for both models (column 'model')."""
    return pd.read_csv(_need("segment_errors.csv"))


def load_tuning_trials() -> pd.DataFrame:
    """Every setting the search tried; cv_rmse is its cross-validated RMSE."""
    return pd.read_csv(_need("tuning_trials.csv"))


def load_walk_forward() -> pd.DataFrame:
    return pd.read_csv(_need("walk_forward.csv"))


def _pair(m, key, nested=None):
    get = (lambda s: m[s][nested[0]][nested[1]]) if nested else (lambda s: m[s][key])
    b, a = get("default"), get("tuned")
    return {"Default (before)": b, "Tuned (after)": a, "Change": a - b, "Change %": (a - b) / abs(b) * 100 if b else None}


def before_after_table() -> pd.DataFrame:
    """Test metrics before and after tuning. For errors a negative change is an improvement; for R² a positive one."""
    m = load_metrics()
    rows = {label: {"Default (before)": m["improvement"][k]["default"], "Tuned (after)": m["improvement"][k]["tuned"],
                    "Change": m["improvement"][k]["change"], "Change %": m["improvement"][k]["change_pct"]}
            for k, label in METRIC_LABELS.items()}
    rows["CV RMSE (mean)"] = _pair(m, "cv_rmse_mean")
    rows["CV RMSE (std)"] = _pair(m, "cv_rmse_std")
    rows["Train RMSE"] = _pair(m, None, ("train", "rmse"))
    rows["Test / train RMSE"] = _pair(m, "overfit_ratio")
    return pd.DataFrame(rows).T


def compare_models() -> pd.DataFrame:
    """Test scores of every model in this folder, best RMSE first."""
    m = load_metrics()
    rows = {"Mean predictor": m["reference"]["mean_predictor"],
            "Single decision tree": m["reference"]["single_decision_tree"],
            "XGBoost (default, before tuning)": m["default"]["test"],
            "XGBoost (tuned, after tuning)": m["tuned"]["test"],
            f"XGBoost ensemble (best {m['ensemble']['members']} settings)": m["ensemble"]["test"]}
    return pd.DataFrame(rows).T.sort_values("rmse")


# ─────────────────────────────────────────────
# 2. CHARTS AND MODELS
# ─────────────────────────────────────────────
def list_plots() -> dict:
    return {p.stem: p for p in sorted(OUT_DIR.glob("*.png"))}


def load_model():
    """The tuned XGBoost model (after tuning)."""
    return joblib.load(_need("model.joblib"))


def load_default_model():
    """The default XGBoost model (before tuning)."""
    return joblib.load(_need("model_default.joblib"))


# ─────────────────────────────────────────────
# 3. FORECAST FOR NEW ROWS
# ─────────────────────────────────────────────
def predict_units(df: pd.DataFrame, tuned: bool = True) -> np.ndarray:
    """Forecast Units_Sold for new rows (tuned=False uses the default model).

    `df` must be in the processed format (columns of data/processed/retail_store_inventory_processed.csv);
    the pipeline's saved preprocessor does the scaling and one-hot encoding.
    """
    from src.backend.data_modeling import FEATURES, PREPROCESSOR_FILE
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"df is missing required columns: {missing}")
    X = joblib.load(PREPROCESSOR_FILE).transform(df[FEATURES])
    model = load_model() if tuned else load_default_model()
    return np.clip(model.predict(X.astype(np.float32)), 0, None)       # units sold cannot be negative


# ─────────────────────────────────────────────
# 4. SUMMARY
# ─────────────────────────────────────────────
def print_summary():
    m = load_metrics()
    pd.options.display.float_format = "{:,.3f}".format
    print("XGBOOST: BEFORE vs AFTER TUNING (test period)\n" + "=" * 60)
    print(before_after_table().to_string())
    print("\nAll models:\n" + compare_models()[["mae", "rmse", "r2", "wape"]].to_string())
    print("\nSettings changed by tuning:\n" + load_param_changes().to_string(index=False))
    t, d, a = m["tuning"], m["default"], m["tuned"]
    print(f"\nSearch: {t['method']}, {t['settings_tried']} settings tried; CV RMSE ranged {t['best_cv_rmse']:.3f} (best) "
          f"to {t['worst_cv_rmse']:.3f} (worst).")
    print(f"Over-fitting: test/train RMSE {d['overfit_ratio']:.2f}x (default) -> {a['overfit_ratio']:.2f}x (tuned).")
    print(f"Ensemble of the best {m['ensemble']['members']} settings: RMSE {m['ensemble']['test']['rmse']:.3f} "
          f"(single tuned {a['test']['rmse']:.3f}).")
    if m["robustness"]["walk_forward"]:
        wf = load_walk_forward()
        print(f"Walk-forward: retraining before each block changes RMSE by "
              f"{(wf['retrained_rmse'].mean() / wf['static_rmse'].mean() - 1):+.1%} on average.")


if __name__ == "__main__":
    print_summary()