import os
import sys
import time

import numpy as np
from sklearn.linear_model import LinearRegression
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.backend.data_modeling import load_model_data
from model.evaluation import (
    evaluate_model, predict_speed, print_single_model_results, save_results, save_model, generate_model_plots
)

# Models, results and plots are saved in an "outputs" folder inside this model's folder
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
# Each model is saved once; the dashboard (src/frontend/config.py) loads it from here

# ─────────────────────────────────────────────
# BASELINE MODEL
# ─────────────────────────────────────────────
def train_linear_regression():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Ordinary least squares on the already scaled / one-hot encoded inputs
    lr_model = LinearRegression()
    t0 = time.perf_counter()
    lr_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    # Evaluate on the held-out (most recent) test dates
    train_pred_lr = lr_model.predict(X_train)
    test_pred_lr = lr_model.predict(X_test)

    results = {
        "linear_regression": {
            "train_metrics": evaluate_model(y_train, train_pred_lr),
            "test_metrics": evaluate_model(y_test, test_pred_lr),
            "timing": {"fit_seconds": fit_seconds, "predict_ms_per_1000": predict_speed(lr_model, X_test)}
        }
    }
    return results, lr_model

def main():
    results, lr_model = train_linear_regression()
    print_single_model_results("linear_regression", results)

    # Save results and model
    save_results(results, "linear_regression_baseline", OUTPUT_DIR)
    save_model(lr_model, "linear_regression_baseline", OUTPUT_DIR)

    # Plots for the baseline
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None

    generate_model_plots(
        lr_model, "linear_regression_baseline", X_train, y_train, X_test, y_test, OUTPUT_DIR,
        feature_names=feature_names,
        importances=np.abs(lr_model.coef_),     # size of each coefficient (the inputs are on a similar scale)
        meta_test=meta_test,
    )

    return results

if __name__ == "__main__":
    main()