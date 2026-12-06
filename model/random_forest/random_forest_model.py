import os
import sys
import time

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.backend.data_modeling import load_model_data, SEED, CV, N_ITER
from model.evaluation import (
    cv_summary, cv_evaluate, predict_speed,
    evaluate_model, compare_model_results, save_results, save_model, generate_model_plots
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

PARAM_GRID_RF = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [8, 10, 12, 15],
    "min_samples_leaf": [1, 2, 3, 4],
    "min_samples_split": [2, 5, 8, 10],
    "max_features": ["sqrt", 0.7, 1.0]
}

# ─────────────────────────────────────────────
# 1. BASE MODEL (no hyperparameter tuning)
# ─────────────────────────────────────────────
def train_random_forest_base():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    rf_model = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    t0 = time.perf_counter()
    rf_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    # Evaluate on the held-out (most recent) test dates
    train_pred_rf = rf_model.predict(X_train)
    test_pred_rf = rf_model.predict(X_test)

    results = {
        "random_forest": {
            "train_metrics": evaluate_model(y_train, train_pred_rf),
            "test_metrics": evaluate_model(y_test, test_pred_rf),
            "cv": cv_evaluate(rf_model, X_train, y_train, CV),   # same folds as the tuned search, so the CV RMSE is comparable
            "timing": {"fit_seconds": fit_seconds, "predict_ms_per_1000": predict_speed(rf_model, X_test)}
        }
    }
    return results, {"random_forest": rf_model}

# ─────────────────────────────────────────────
# 2. TUNED MODEL (with hyperparameter tuning)
# ─────────────────────────────────────────────
def train_random_forest_tuned():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Tune Random Forest Regressor: N_ITER random combinations, validated with time-ordered CV
    rf_model = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    rf_search = RandomizedSearchCV(
        rf_model,
        PARAM_GRID_RF,
        n_iter=N_ITER,
        cv=CV,
        scoring='neg_mean_squared_error',
        random_state=SEED,
    )
    t0 = time.perf_counter()
    rf_search.fit(X_train, y_train)
    tuning_seconds = time.perf_counter() - t0

    best_rf = rf_search.best_estimator_

    # Evaluate on the held-out (most recent) test dates
    train_pred_rf = best_rf.predict(X_train)
    test_pred_rf = best_rf.predict(X_test)

    results = {
        "random_forest": {
            "best_params": rf_search.best_params_,
            "train_metrics": evaluate_model(y_train, train_pred_rf),
            "test_metrics": evaluate_model(y_test, test_pred_rf),
            "cv": cv_summary(rf_search),
            "timing": {"tuning_seconds": tuning_seconds, "fit_seconds": float(getattr(rf_search, "refit_time_", float("nan"))),
                       "predict_ms_per_1000": predict_speed(best_rf, X_test)}
        }
    }
    return results, {"random_forest": best_rf}

def main():
    # Train base and tuned models
    base_results, base_models = train_random_forest_base()
    tuned_results, tuned_models = train_random_forest_tuned()

    # Compare default vs tuned models
    compare_model_results(base_results, tuned_results)

    # Save results and models
    save_results(base_results, "random_forest_base", OUTPUT_DIR)
    save_model(base_models["random_forest"], "random_forest_base", OUTPUT_DIR)
    save_results(tuned_results, "random_forest_tuned", OUTPUT_DIR)
    save_model(tuned_models["random_forest"], "random_forest_tuned", OUTPUT_DIR)

    # Plots for the tuned model
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None
    best_rf = tuned_models["random_forest"]

    generate_model_plots(
        best_rf, "random_forest_tuned", X_train, y_train, X_test, y_test, OUTPUT_DIR,
        feature_names=feature_names,
        importances=best_rf.feature_importances_,
        validation_param=("max_depth", [3, 5, 10, 15, 20]),
        meta_test=meta_test,
    )

    return base_results, tuned_results

if __name__ == "__main__":
    main()