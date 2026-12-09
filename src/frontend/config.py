"""Paths, model list and default inventory rules for the dashboard. Column names come from the backend code."""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parents[2]          # src/frontend/config.py -> project root
for p in (ROOT_DIR, ROOT_DIR / "src" / "backend"):       # so `data_modeling` and `model.*` can be imported
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import src.backend.data_modeling as _dm  # noqa: E402
from src.backend.data_modeling import DATE_COL, FEATURES, STOCK_COLS, TARGET, get_feature_columns  # noqa: E402,F401

TRAIN_FILE, TEST_FILE, PREPROCESSOR_FILE = Path(_dm.TRAIN_FILE), Path(_dm.TEST_FILE), Path(_dm.PREPROCESSOR_FILE)
N_ITER, SEED, CV_FOLDS = _dm.N_ITER, _dm.SEED, _dm.CV.n_splits     # tuning settings shared by every model script


PROCESSED_FILE = ROOT_DIR / "data" / "processed" / "retail_store_inventory_processed.csv"
MODEL_DIR = ROOT_DIR / "model"
ROLLING_SUMMARY_FILE = MODEL_DIR / "comparison" / "rolling_summary_h7_s7.csv"     # written by model/rolling_evaluation.py
ROLLING_WINDOWS_FILE = MODEL_DIR / "comparison" / "rolling_windows_h7_s7.csv"


@dataclass(frozen=True)
class ModelSpec:
    """A model of the sidebar / Predict tab: the saved (tuned or baseline) file of one algorithm."""
    name: str
    file: Path


@dataclass(frozen=True)
class VariantSpec:
    """One saved model for the Model comparison tab: an algorithm (family) in its Default or Tuned version."""
    family: str                 # "Random Forest"
    version: str                # "Default" | "Tuned"
    result_key: str             # key inside the *_results.json file
    model_file: Path            # fitted estimator saved by the model script
    results_file: Path          # metrics (+ best_params for tuned) saved by the model script
    plot_prefix: Optional[str]  # prefix of the PNG plots saved for the tuned model (None for default)

    @property
    def name(self):
        return f"{self.family} ({self.version})"

    @property
    def file(self):                # same attribute name as ModelSpec, so LoadedModel accepts both
        return self.model_file


def _variants():
    # family, folder / result key, default file stem, tuned file stem (the tuned stem is also the plot prefix)
    table = [
        ("SVR", "svr", "svr_base", "svr_tuned"),
        ("Random Forest", "random_forest", "random_forest_base", "random_forest_tuned"),
        ("XGBoost", "xgboost", "xgboost_base", "xgboost_tuned"),
        ("MLP", "mlp", "mlp_base", "mlp_tuned"),
    ]
    out = []
    for family, key, base_stem, tuned_stem in table:
        outputs = MODEL_DIR / key / "outputs"
        out.append(VariantSpec(family, "Default", key, outputs / f"{base_stem}.joblib", outputs / f"{key}_base_results.json", None))
        out.append(VariantSpec(family, "Tuned", key, outputs / f"{tuned_stem}.joblib", outputs / f"{key}_tuned_results.json", tuned_stem))
    # The Linear Regression baseline is a single model (no default / tuned pair): the other models are compared against it
    lr = MODEL_DIR / "linear_regression" / "outputs"
    out.insert(0, VariantSpec("Linear Regression", "Baseline", "linear_regression", lr / "linear_regression_baseline.joblib",
                              lr / "linear_regression_baseline_results.json", "linear_regression_baseline"))
    return out


VARIANTS = _variants()     # 4 algorithms x (default, tuned) + the Linear Regression baseline = 9 models

# Models of the sidebar and the Predict tab: the tuned version of each algorithm and the baseline. They are the same
# saved files that the Model comparison tab scores, so every model is saved once and the numbers match what is used.
MODELS = [ModelSpec(v.family, v.model_file) for v in VARIANTS if v.version in ("Tuned", "Baseline")]

# Default inventory rules (all adjustable in the sidebar)
UNDERSTOCK_DAYS = 14     # stock covers fewer days of predicted demand than this -> understocking
OVERSTOCK_DAYS = 40      # stock covers more days than this -> overstocking
TARGET_DAYS = 21         # replenish up to / trim down to this many days of cover
HIGH_DEMAND_PCT = 90     # "high demand" = predicted units above this percentile of past sales
SAFETY_MARGIN_PCT = 0    # % added to predicted demand before cover is worked out (the models under-predict; see "Window bias %"
                         # in model/comparison/rolling_summary_*.csv for how much). 0 = off

STATUS_COLORS = {"Understocking": "#d62728", "Overstocking": "#ff7f0e", "Sufficient stock": "#2ca02c"}
STATUS_ICONS = {"Understocking": "🔴", "Overstocking": "🟠", "Sufficient stock": "🟢"}