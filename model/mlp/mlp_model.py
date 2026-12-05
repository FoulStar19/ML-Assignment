import os
import sys
import time

from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.backend.data_modeling import load_model_data, SEED, CV, N_ITER
from model.evaluation import (
    cv_summary, cv_evaluate, predict_speed,
    evaluate_model, compare_model_results, save_results, save_model,
    generate_model_plots
)

# Models, results and plots are saved in an "outputs" folder inside this model's folder.
# Each model is saved once; the dashboard (src/frontend/config.py) loads the tuned file from here.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

# Hyperparameters to search ("regressor__" because the MLP sits inside make_mlp). Defined once here:
# the dashboard (comparison.py) imports this same dict, so the search space it displays can never
# drift from what was actually tuned.
# alpha is the L2 regularization; early_stopping (set on the estimator) is another form of regularization.
PARAM_GRID_MLP = {
    "regressor__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64, 32)],
    "regressor__activation": ["relu", "tanh"],
    "regressor__alpha": [0.0001, 0.001, 0.01],
    "regressor__learning_rate_init": [0.001, 0.01],
}

def make_mlp(**params):
    # The inputs are already scaled, so the target (Units_Sold) is scaled too: neural networks
    # train much better when y is on a small scale. Predictions are converted back automatically.
    return TransformedTargetRegressor(regressor=MLPRegressor(**params), transformer=StandardScaler())

# ─────────────────────────────────────────────
# 1. BASE MODEL (no hyperparameter tuning)
# ─────────────────────────────────────────────
def train_mlp_base():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Train a base MLP model (sklearn defaults: 1 hidden layer of 100 units, ReLU, Adam)
    mlp_model = make_mlp(random_state=SEED)
    t0 = time.perf_counter()
    mlp_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    # Evaluate on the held-out (most recent) test dates
    train_pred_mlp = mlp_model.predict(X_train)
    test_pred_mlp = mlp_model.predict(X_test)

    results = {
        "mlp": {
            "train_metrics": evaluate_model(y_train, train_pred_mlp),
            "test_metrics": evaluate_model(y_test, test_pred_mlp),
            "cv": cv_evaluate(mlp_model, X_train, y_train, CV),   # same folds as the tuned search, so the CV RMSE is comparable
            "timing": {"fit_seconds": fit_seconds, "predict_ms_per_1000": predict_speed(mlp_model, X_test)}
        }
    }
    return results, {"mlp": mlp_model}

# ─────────────────────────────────────────────
# 2. TUNED MODEL (with hyperparameter tuning)
# ─────────────────────────────────────────────
def train_mlp_tuned():
    X_train, y_train, X_test, y_test, meta_test = load_model_data()

    # Tune MLP Regressor: N_ITER random combinations, validated with time-ordered CV
    # early_stopping holds out 10% of each training fold to stop when validation score stops improving
    mlp_model = make_mlp(
        max_iter=500,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=SEED,
    )
    mlp_search = RandomizedSearchCV(
        mlp_model,
        PARAM_GRID_MLP,
        n_iter=N_ITER,
        cv=CV,
        scoring='neg_mean_squared_error',
        random_state=SEED,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    mlp_search.fit(X_train, y_train)
    tuning_seconds = time.perf_counter() - t0

    best_mlp = mlp_search.best_estimator_

    # Check that training stopped by itself (early stopping) and did not just run out of iterations
    print(f"MLP stopped after {best_mlp.regressor_.n_iter_} iterations (maximum {best_mlp.regressor_.max_iter})")

    # Evaluate on the held-out (most recent) test dates
    train_pred_mlp = best_mlp.predict(X_train)
    test_pred_mlp = best_mlp.predict(X_test)

    results = {
        "mlp": {
            "best_params": mlp_search.best_params_,
            "train_metrics": evaluate_model(y_train, train_pred_mlp),
            "test_metrics": evaluate_model(y_test, test_pred_mlp),
            "cv": cv_summary(mlp_search),
            "timing": {"tuning_seconds": tuning_seconds, "fit_seconds": float(getattr(mlp_search, "refit_time_", float("nan"))),
                       "predict_ms_per_1000": predict_speed(best_mlp, X_test)}
        }
    }
    return results, {"mlp": best_mlp}

def main():
    # Train base and tuned models
    base_results, base_models = train_mlp_base()
    tuned_results, tuned_models = train_mlp_tuned()

    # Compare default vs tuned models
    compare_model_results(base_results, tuned_results)

    # Save results and models
    save_results(base_results, "mlp_base", OUTPUT_DIR)
    save_model(base_models["mlp"], "mlp_base", OUTPUT_DIR)
    save_results(tuned_results, "mlp_tuned", OUTPUT_DIR)
    save_model(tuned_models["mlp"], "mlp_tuned", OUTPUT_DIR)

    # Plots for the tuned model
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None
    best_mlp = tuned_models["mlp"]

    generate_model_plots(
        best_mlp, "mlp_tuned", X_train, y_train, X_test, y_test, OUTPUT_DIR,
        feature_names=feature_names,
        importances=None,                                        # MLP has no built-in importances (permutation is used)
        loss_curves=(best_mlp.regressor_.loss_curve_, None, "Epochs", "Training loss (on the scaled target)"),   # training loss per epoch
        validation_param=("regressor__alpha", [0.0001, 0.001, 0.01, 0.1, 1.0]),
        meta_test=meta_test,
    )

    return base_results, tuned_results

if __name__ == "__main__":
    main()