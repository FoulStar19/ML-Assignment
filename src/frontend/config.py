import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parents[2]          
for p in (ROOT_DIR, ROOT_DIR / "src" / "backend"):       
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import src.backend.data_modeling as _dm  
from src.backend.data_modeling import DATE_COL, FEATURES, STOCK_COLS, TARGET, get_feature_columns  
TRAIN_FILE, TEST_FILE, PREPROCESSOR_FILE = Path(_dm.TRAIN_FILE), Path(_dm.TEST_FILE), Path(_dm.PREPROCESSOR_FILE)
N_ITER, SEED, CV_FOLDS = _dm.N_ITER, _dm.SEED, _dm.CV.n_splits     


PROCESSED_FILE = ROOT_DIR / "data" / "processed" / "retail_store_inventory_processed.csv"
MODEL_DIR = ROOT_DIR / "model"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    file: Path


@dataclass(frozen=True)
class VariantSpec:
    family: str                
    version: str           
    result_key: str  
    model_file: Path   
    results_file: Path      
    plot_prefix: Optional[str]
    @property
    def name(self):
        return f"{self.family} ({self.version})"

    @property
    def file(self):             
        return self.model_file


def _variants():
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
    lr = MODEL_DIR / "linear_regression" / "outputs"
    out.insert(0, VariantSpec("Linear Regression", "Baseline", "linear_regression", lr / "linear_regression_baseline.joblib",
                              lr / "linear_regression_baseline_results.json", "linear_regression_baseline"))
    return out


VARIANTS = _variants()     

MODELS = [ModelSpec(v.family, v.model_file) for v in VARIANTS if v.version in ("Tuned", "Baseline")]

# Default inventory rules (all adjustable in the sidebar)
UNDERSTOCK_DAYS = 14    
OVERSTOCK_DAYS = 40      
TARGET_DAYS = 21        
HIGH_DEMAND_PCT = 90     

STATUS_COLORS = {"Understocking": "#d62728", "Overstocking": "#ff7f0e", "Sufficient stock": "#2ca02c"}
STATUS_ICONS = {"Understocking": "🔴", "Overstocking": "🟠", "Sufficient stock": "🟢"}