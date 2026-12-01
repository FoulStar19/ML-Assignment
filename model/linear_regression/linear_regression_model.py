import os
import sys

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.backend.data_modeling import load_model_data, CV
from model.evaluation import (
    evaluate_model, compare_model_results, save_results, save_model, generate_model_plots
)

# Models, results and plots are saved in an "outputs" folder inside this model's folder
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
# The dashboard (src/frontend/config.py) loads its model from this folder / OUTPUT_DIR
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# 1. BASE MODEL (plain linear regression, no regularization)
# ─────────────────────────────────────────────
def train_linear_regression_base():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Train a base Linear Regression model (ordinary least squares)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    # Evaluate on the held-out (most recent) test dates
    train_pred_lr = lr_model.predict(X_train)
    test_pred_lr = lr_model.predict(X_test)

    results = {
        "linear_regression": {
            "train_metrics": evaluate_model(y_train, train_pred_lr),
            "test_metrics": evaluate_model(y_test, test_pred_lr)
        }
    }
    return results, {"linear_regression": lr_model}

# ─────────────────────────────────────────────
# 2. TUNED MODEL (Ridge = linear regression + L2 regularization, alpha tuned)
# ─────────────────────────────────────────────
def train_linear_regression_tuned():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Define hyperparameter grid for Ridge (alpha = strength of the regularization, wide log-scale range)
    param_grid_ridge = {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}

    # Tune Ridge Regression with time-ordered CV
    ridge_model = Ridge()
    ridge_search = GridSearchCV(ridge_model, param_grid_ridge, cv=CV, scoring='neg_mean_squared_error')
    ridge_search.fit(X_train, y_train)

    best_ridge = ridge_search.best_estimator_

    # Evaluate on the held-out (most recent) test dates
    train_pred_ridge = best_ridge.predict(X_train)
    test_pred_ridge = best_ridge.predict(X_test)

    results = {
        "linear_regression": {
            "best_params": ridge_search.best_params_,
            "train_metrics": evaluate_model(y_train, train_pred_ridge),
            "test_metrics": evaluate_model(y_test, test_pred_ridge)
        }
    }
    return results, {"linear_regression": best_ridge}

def main():
    # Train base and tuned models
    base_results, base_models = train_linear_regression_base()
    tuned_results, tuned_models = train_linear_regression_tuned()

    # Compare default vs tuned models
    compare_model_results(base_results, tuned_results)

    # Save results and models
    save_results(base_results, "linear_regression_base", OUTPUT_DIR)
    save_model(base_models["linear_regression"], "linear_regression_base", OUTPUT_DIR)
    save_results(tuned_results, "linear_regression_tuned", OUTPUT_DIR)
    save_model(tuned_models["linear_regression"], "ridge_tuned", OUTPUT_DIR)

    # Plots for the tuned model
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None
    best_ridge = tuned_models["linear_regression"]

    # Model file used by the dashboard
    save_model({"model": best_ridge, "features": feature_names}, "linear_regression_model", MODEL_DIR)

    generate_model_plots(
        best_ridge, "ridge_tuned", X_train, y_train, X_test, y_test, OUTPUT_DIR,
        feature_names=feature_names,
        importances=np.abs(best_ridge.coef_),          # |coefficient| as importance
        validation_param=("alpha", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]),
        meta_test=meta_test,
    )

    return base_results, tuned_results

if __name__ == "__main__":
    main()