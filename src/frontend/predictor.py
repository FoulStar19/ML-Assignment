"""Loads the trained models and turns form inputs / test rows into predictions."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from .config import FEATURES, MODELS, PREPROCESSOR_FILE, TEST_FILE, VARIANTS, ModelSpec


class LoadedModel:
    """One trained model behind a single predict(X) call. X = encoded model inputs (as in train.csv).

    `spec` is a ModelSpec or a VariantSpec (anything with name and file)."""

    def __init__(self, spec):
        obj = joblib.load(spec.file)
        self.name = spec.name
        names = getattr(obj, "feature_names_in_", None)
        self.columns = list(names) if names is not None else []
        self.members = [obj]
        self.estimator = obj
        # XGBoost trained on plain arrays has no column names, so it is given a float32 array
        self.as_array = not self.columns and hasattr(obj, "get_booster")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns] if self.columns else X
        if self.as_array:
            X = np.asarray(X, dtype=np.float32)
        pred = np.mean([m.predict(X) for m in self.members], axis=0)
        return np.clip(pred, 0, None)                 # units sold cannot be negative


def available_models():
    return [m for m in MODELS if m.file.exists()]


# Cached functions: an argument starting with "_" is NOT part of Streamlit's cache key. The file time stamps below
# have no underscore on purpose, so retraining a model (or rebuilding the test file) refreshes the cache.
@st.cache_resource(show_spinner="Loading model...")
def load_model(name, mtime):
    spec = next(m for m in MODELS if m.name == name)
    return LoadedModel(spec)


def get_model(spec: ModelSpec) -> LoadedModel:
    return load_model(spec.name, spec.file.stat().st_mtime)


@st.cache_resource
def load_preprocessor():
    return joblib.load(PREPROCESSOR_FILE)


def build_inputs(**v) -> pd.DataFrame:
    """One processed-format row from form values (the same derived columns as data_transforming)."""
    price, disc = v["unit_price"], v["discount"]
    row = {
        "Promotion": int(v["promotion"]), "Holiday": int(v["holiday"]), "Month": int(v["month"]),
        "Unit_Price": price, "Discount_Percent": disc, "Marketing_Spend": v["marketing"],
        "Customer_Footfall": v["footfall"],
        "Log_Effective_Price": float(np.log(price * (1 - disc / 100))),
        "Price_Gap": price / v["competitor_price"],
        "Product_Category": v["category"], "Product_Subcategory": v["subcategory"],
        "Weather_Condition": v["weather"], "Store_Type": v["store_type"],
    }
    return pd.DataFrame([row])[FEATURES]


def encode(df_processed: pd.DataFrame) -> pd.DataFrame:
    """Scale / one-hot rows with the preprocessor saved by the pipeline (so they match the training rows)."""
    return load_preprocessor().transform(df_processed[FEATURES])


@st.cache_data(show_spinner="Scoring the test period...")
def test_predictions(name, model_mtime, data_stamp, _X):
    spec = next(m for m in MODELS if m.name == name)
    return get_model(spec).predict(_X)


def predict_test(spec: ModelSpec, X) -> np.ndarray:
    """Predictions of a sidebar model on the test rows (cached; refreshed when the model or the test file changes)."""
    return test_predictions(spec.name, spec.file.stat().st_mtime, TEST_FILE.stat().st_mtime, X)

# ─────────────────────────────────────────────
# The 9 models of the Model comparison tab (4 algorithms x default / tuned + the Linear Regression baseline)
# ─────────────────────────────────────────────
def available_variants():
    return [v for v in VARIANTS if v.model_file.exists()]


@st.cache_resource(show_spinner="Loading model...")
def load_variant(name, mtime):
    spec = next(v for v in VARIANTS if v.name == name)
    return LoadedModel(spec)


def get_variant(spec) -> LoadedModel:
    return load_variant(spec.name, spec.model_file.stat().st_mtime)


@st.cache_data(show_spinner="Scoring the test period...")
def variant_predictions(name, model_mtime, data_stamp, _X):
    spec = next(v for v in VARIANTS if v.name == name)
    return get_variant(spec).predict(_X)


def predict_variant(spec, X, data_stamp) -> np.ndarray:
    """Predictions of one default / tuned model on the test rows (cached; `data_stamp` = test file time stamp)."""
    return variant_predictions(spec.name, spec.model_file.stat().st_mtime, data_stamp, X)


# ─────────────────────────────────────────────
# Daily demand forecast for a scenario (used by the seasonality check; same inputs as the rolling evaluation's "estimated" mode)
# ─────────────────────────────────────────────
def forecast_daily(values, start, days, model: LoadedModel, profile) -> np.ndarray:
    """Predicted units per day for `days` days from `start`, for one scenario (`values` as in build_inputs).

    Price, discount, promotion, weather and store type stay as given. For each day the month is that day's, footfall and marketing
    are the typical value of that calendar day (`profile`, see data.seasonal_profile), and the holiday flag is blended by that day's
    holiday probability: (1 - p) x prediction with Holiday = 0 + p x prediction with Holiday = 1."""
    dates = pd.date_range(start, periods=days)
    rows = {0: [], 1: []}
    p_holiday = np.empty(len(dates))
    for i, d in enumerate(dates):
        md = d.strftime("%m-%d")
        p_holiday[i] = float(profile["holiday"][md])
        for flag in (0, 1):
            rows[flag].append(build_inputs(**{**values, "month": d.month, "footfall": profile["footfall"][md],
                                              "marketing": profile["marketing"][md], "holiday": bool(flag)}))
    pred0 = model.predict(encode(pd.concat(rows[0], ignore_index=True)))
    pred1 = model.predict(encode(pd.concat(rows[1], ignore_index=True)))
    return (1 - p_holiday) * pred0 + p_holiday * pred1