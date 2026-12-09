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


def _level_for(profile, kind):
    """Function date -> typical `kind` ("footfall" / "marketing") for that day of the year (per month if no daily profile)."""
    by_day, by_month = profile.get(f"{kind}_by_day"), profile[f"{kind}_by_month"]
    return (lambda day: by_day[pd.Timestamp(day).strftime("%m-%d")]) if by_day else (lambda day: by_month[pd.Timestamp(day).month])


def _planned_discount(day, promos):
    """Discount % of the planned promotion window that covers `day` (the highest one if windows overlap), or None."""
    hits = [int(p["discount"]) for p in (promos or []) if p["start"] <= day <= p["end"]]
    return max(hits) if hits else None


def forecast_daily(values, start, n_days, model, profile, promos=None) -> np.ndarray:
    """Expected units for each of `n_days` days from `start`.

    `promos` = optional planned promotion windows, a list of {"start": Timestamp, "end": Timestamp, "discount": int} (both ends
    included). On a day inside a window the discount is the window's, and a promotion is running (the same rule as the rest of
    the dashboard: a discount means a promotion; the Promotion toggle keeps it on at 0%). Outside the windows the scenario's own
    discount and promotion apply, as before."""
    start = pd.Timestamp(start)
    days = [start + pd.Timedelta(days=d) for d in range(n_days)]
    ff, mk = _level_for(profile, "footfall"), _level_for(profile, "marketing")      # typical footfall / marketing of each calendar day
    rows = []
    for day in days:
        for holiday in (False, True):
            v = {**values, "month": day.month, "holiday": holiday,
                 "footfall": values["footfall"] * ff(day) / ff(start),
                 "marketing": values["marketing"] * mk(day) / mk(start)}
            planned = _planned_discount(day, promos)
            if planned is not None:
                v["discount"] = planned
                v["promotion"] = planned > 0 or bool(values.get("promo_toggle", False))
            rows.append(build_inputs(**v))
    pred = model.predict(encode(pd.concat(rows, ignore_index=True))).reshape(n_days, 2)
    p = np.array([profile["holiday_prob"][day.strftime("%m-%d")] for day in days])
    return (1 - p) * pred[:, 0] + p * pred[:, 1]