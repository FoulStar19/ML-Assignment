import os
import sys
import time

import numpy as np
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.backend.data_modeling import load_model_data, SEED, CV, N_ITER
from model.evaluation import (
    cv_summary, cv_evaluate, predict_speed,
    evaluate_model, compare_model_results, save_results, save_model, generate_model_plots
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

PARAM_DIST_SVR = {
    "regressor__C": loguniform(0.1, 100),
    "regressor__epsilon": loguniform(0.01, 0.5),
    "regressor__gamma": ["scale", "auto", 0.001, 0.003, 0.01, 0.03, 0.1],
}

def make_svr(**params):
    return TransformedTargetRegressor(regressor=SVR(**params), transformer=StandardScaler())

# ─────────────────────────────────────────────
# 1. BASE MODEL (no hyperparameter tuning)
# ─────────────────────────────────────────────
def train_svr_base():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Train a base SVR model (sklearn defaults: RBF kernel, C=1, epsilon=0.1, gamma="scale")
    svr_model = make_svr(cache_size=1000)
    t0 = time.perf_counter()
    svr_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    # Evaluate on the held-out (most recent) test dates
    train_pred_svr = svr_model.predict(X_train)
    test_pred_svr = svr_model.predict(X_test)

    results = {
        "svr": {
            "train_metrics": evaluate_model(y_train, train_pred_svr),
            "test_metrics": evaluate_model(y_test, test_pred_svr),
            "cv": cv_evaluate(svr_model, X_train, y_train, CV),   # same folds as the tuned search, so the CV RMSE is comparable
            "timing": {"fit_seconds": fit_seconds, "predict_ms_per_1000": predict_speed(svr_model, X_test)}
        }
    }
    return results, {"svr": svr_model}

# ─────────────────────────────────────────────
# 2. TUNED MODEL (with hyperparameter tuning)
# ─────────────────────────────────────────────
def train_svr_tuned():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    svr_model = make_svr(kernel="rbf", cache_size=1000)
    svr_search = RandomizedSearchCV(
        svr_model,
        PARAM_DIST_SVR,
        n_iter=N_ITER,
        cv=CV,
        scoring='neg_mean_squared_error',
        random_state=SEED,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    svr_search.fit(X_train, y_train)
    tuning_seconds = time.perf_counter() - t0

    best_svr = svr_search.best_estimator_

    n_sv = len(best_svr.regressor_.support_)
    print(f"SVR keeps {n_sv:,} support vectors out of {len(X_train):,} training rows ({n_sv / len(X_train):.0%})")

    # Evaluate on the held-out (most recent) test dates
    train_pred_svr = best_svr.predict(X_train)
    test_pred_svr = best_svr.predict(X_test)

    results = {
        "svr": {
            "best_params": svr_search.best_params_,
            "train_metrics": evaluate_model(y_train, train_pred_svr),
            "test_metrics": evaluate_model(y_test, test_pred_svr),
            "cv": cv_summary(svr_search),
            "timing": {"tuning_seconds": tuning_seconds, "fit_seconds": float(getattr(svr_search, "refit_time_", float("nan"))),
                       "predict_ms_per_1000": predict_speed(best_svr, X_test)}
        }
    }
    return results, {"svr": best_svr}

def main():
    # Train base and tuned models
    base_results, base_models = train_svr_base()
    tuned_results, tuned_models = train_svr_tuned()

    # Compare default vs tuned models
    compare_model_results(base_results, tuned_results)

    # Save results and models
    save_results(base_results, "svr_base", OUTPUT_DIR)
    save_model(base_models["svr"], "svr_base", OUTPUT_DIR)
    save_results(tuned_results, "svr_tuned", OUTPUT_DIR)
    save_model(tuned_models["svr"], "svr_tuned", OUTPUT_DIR)

    # Plots for the tuned model
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None
    best_svr = tuned_models["svr"]

    # Validation curve on C: shows where the model goes from underfitting to overfitting.
    generate_model_plots(
        best_svr, "svr_tuned", X_train, y_train, X_test, y_test, OUTPUT_DIR,
        feature_names=feature_names,
        importances=None,   # an RBF SVR has no built-in importances (permutation is used)
        validation_param=("regressor__C", [0.1, 1.0, 10.0, 100.0]),
        meta_test=meta_test,
    )

    return base_results, tuned_results

if __name__ == "__main__":
    main()