import argparse
import os
import sys

from data_loading import data_load
from data_cleaning import data_clean
from data_transforming import data_transform
from data_modeling import data_model

# ─────────────────────────────────────────────
# 0. FILE PATHS
# ─────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)
RAW_DATA_FILE = os.path.join(ROOT_DIR, "data", "raw", "retail_sales_forecast_dataset.csv")
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, "retail_store_inventory_processed.csv")
MODEL_COMPARISON_DIR = os.path.join(ROOT_DIR, "model", "comparison")


class PipelineError(Exception):
    """A pipeline stage failed (the message says which one and why)."""


def _stage(label, fn, *args, **kwargs):
    """Run one stage; any error is reported with the name of the stage instead of a bare traceback."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        raise PipelineError(f"{label} failed: {type(e).__name__}: {e}") from e


def run_pipeline(run_training=True, outlier_action="report", skip_models=()):
    # Create the output folder if it doesn't exist yet - just in case
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # ─────────────────────────────────────────────
    # 1. LOAD DATA
    # ─────────────────────────────────────────────
    df_loaded = _stage("Loading the raw data", data_load, RAW_DATA_FILE)

    # ─────────────────────────────────────────────
    # 2. DATA CLEANING
    # ─────────────────────────────────────────────
    df_cleaned = _stage("Data cleaning", data_clean, df_loaded, outlier_action=outlier_action)

    # ─────────────────────────────────────────────
    # 3. DATA TRANSFORMATION
    # ─────────────────────────────────────────────
    df_transformed = _stage("Data transformation", data_transform, df_cleaned)

    # ─────────────────────────────────────────────
    # 4. SAVE PROCESSED DATA
    # ─────────────────────────────────────────────
    _stage("Saving the processed data", df_transformed.to_csv, PROCESSED_DATA_FILE, index=False)
    print(f"Processed data saved to {PROCESSED_DATA_FILE}\n")

    # ─────────────────────────────────────────────
    # 5. PREPARE FOR MODELING (train/test split, encoding, scaling)
    # ─────────────────────────────────────────────
    _stage("Train/test split and encoding", data_model, PROCESSED_DATA_FILE)

    # ─────────────────────────────────────────────
    # 6. TRAIN MODELS
    # ─────────────────────────────────────────────
    if run_training:
        from data_training import train_models
        all_results = _stage("Model training", train_models, skip=skip_models)

        # ─────────────────────────────────────────────
        # 7. COMPARE ALL MODELS
        # ─────────────────────────────────────────────
        from model.evaluation import compare_all_models
        _stage("Model comparison", compare_all_models, all_results, output_dir=MODEL_COMPARISON_DIR)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load -> clean -> transform -> split/encode -> train the models")
    parser.add_argument("--skip-training", "--skip-modeling", dest="skip_training", action="store_true",
                        help="build the processed CSV and the train/test files, but do not train the models")
    parser.add_argument("--skip-models", nargs="+", default=[], metavar="MODEL",
                        help="do not train these models (svr random_forest xgboost mlp); their saved results are reused in the comparison")
    parser.add_argument("--outlier-action", choices=["report", "cap"], default="report",
                        help="report outliers only (default) or cap them in the input columns")
    args = parser.parse_args()
    try:
        run_pipeline(run_training=not args.skip_training, outlier_action=args.outlier_action, skip_models=args.skip_models)
    except PipelineError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)