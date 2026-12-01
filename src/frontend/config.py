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


@dataclass(frozen=True)
class ModelSpec:
    name: str
    file: Path
    kind: str      # "plain" = a fitted estimator, "linear" / "mlp" = the dict saved by that model script


MODELS = [
    ModelSpec("Linear Regression", MODEL_DIR / "linear_regression" / "linear_regression_model.joblib", "linear"),
    ModelSpec("Random Forest", MODEL_DIR / "random_forest" / "random_forest.joblib", "plain"),
    ModelSpec("XGBoost", MODEL_DIR / "xgboost" / "outputs" / "model.joblib", "plain"),
    ModelSpec("MLP", MODEL_DIR / "mlp" / "mlp_model.joblib", "mlp"),
]


@dataclass(frozen=True)
class VariantSpec:
    """One saved model for the Model comparison tab: an algorithm (family) in its Default or Tuned version."""
    family: str                 # "Random Forest"
    version: str                # "Default" | "Tuned"
    result_key: str             # key inside the *_results.json file
    model_file: Path            # fitted estimator saved by the model script
    results_file: Path          # metrics (+ best_params for tuned) saved by the model script
    plot_prefix: Optional[str]  # prefix of the PNG plots saved for the tuned model (None for default)
    kind: str = "plain"         # every variant file is a plain fitted estimator

    @property
    def name(self):
        return f"{self.family} ({self.version})"

    @property
    def file(self):                # same attribute name as ModelSpec, so LoadedModel accepts both
        return self.model_file


def _variants():
    # family, folder / result key, default file stem, tuned file stem (the tuned stem is also the plot prefix)
    table = [
        ("Linear Regression", "linear_regression", "linear_regression_base", "ridge_tuned"),
        ("Random Forest", "random_forest", "random_forest_base", "random_forest_tuned"),
        ("XGBoost", "xgboost", "xgboost_base", "xgboost_tuned"),
        ("MLP", "mlp", "mlp_base", "mlp_tuned"),
    ]
    out = []
    for family, key, base_stem, tuned_stem in table:
        outputs = MODEL_DIR / key / "outputs"
        out.append(VariantSpec(family, "Default", key, outputs / f"{base_stem}.joblib", outputs / f"{key}_base_results.json", None))
        out.append(VariantSpec(family, "Tuned", key, outputs / f"{tuned_stem}.joblib", outputs / f"{key}_tuned_results.json", tuned_stem))
    return out


VARIANTS = _variants()     # 4 algorithms x (default, tuned) = 8 models

# Default inventory rules (all adjustable in the sidebar)
UNDERSTOCK_DAYS = 14     # stock covers fewer days of predicted demand than this -> understocking
OVERSTOCK_DAYS = 40      # stock covers more days than this -> overstocking
TARGET_DAYS = 21         # replenish up to / trim down to this many days of cover
HIGH_DEMAND_PCT = 90     # "high demand" = predicted units above this percentile of past sales

STATUS_COLORS = {"Understocking": "#d62728", "Overstocking": "#ff7f0e", "Sufficient stock": "#2ca02c"}
STATUS_ICONS = {"Understocking": "🔴", "Overstocking": "🟠", "Sufficient stock": "🟢"}