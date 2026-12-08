import json
import os
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, median_absolute_error
from sklearn.model_selection import learning_curve, validation_curve, TimeSeriesSplit

from data_transforming import CAT_COLS   # to add the one-hot columns back together in the importance plots

LINE = "─" * 45
CV_PLOTS = TimeSeriesSplit(n_splits=3)   # CV used by the learning / validation curves (time order is kept)

# ─────────────────────────────────────────────
# 1. EVALUATION METRICS (MAE, MSE, RMSE, R², MAPE, WAPE, MedAE, Bias)
# ─────────────────────────────────────────────
def evaluate_model(y_true, y_pred):
    # Ensure inputs are numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Calculate metrics
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)

    # MAPE only over rows where the actual value is not 0 (a percentage of 0 is undefined)
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100 if nonzero.any() else 0.0

    # WAPE = total absolute error / total actual sales (more stable than MAPE when some values are small)
    total_actual = np.sum(np.abs(y_true))
    wape = np.sum(np.abs(y_true - y_pred)) / total_actual * 100 if total_actual else 0.0

    # Calculate Bias
    bias = np.mean(y_pred - y_true)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R²": r2,
        "MAPE": mape,
        "WAPE": wape,
        "MedAE": medae,
        "Bias": bias
    }

def cv_summary(search):
    """Cross-validation RMSE of the best setting found by a RandomizedSearchCV (mean and spread over the time-ordered folds).

    The search is scored with neg_mean_squared_error, so each fold's RMSE = sqrt(-score)."""
    i = search.best_index_
    folds = [float(np.sqrt(-search.cv_results_[f"split{k}_test_score"][i])) for k in range(search.n_splits_)]
    return {"cv_rmse_mean": float(np.mean(folds)), "cv_rmse_std": float(np.std(folds)), "cv_folds": len(folds)}

def cv_evaluate(model, X, y, cv):
    """Cross-validation RMSE of a model with fixed settings (the default models and the baseline have no search to read it from).

    Same time-ordered folds and same result format as cv_summary, so the numbers can be compared with the tuned models:
    each fold trains a fresh copy on the past and is scored (RMSE) on the next block of dates."""
    def take(data, idx):
        return data.iloc[idx] if hasattr(data, "iloc") else data[idx]
    folds = []
    for train_idx, val_idx in cv.split(X):
        fold_model = clone(model).fit(take(X, train_idx), take(y, train_idx))
        pred = fold_model.predict(take(X, val_idx))
        folds.append(float(np.sqrt(mean_squared_error(take(y, val_idx), pred))))
    return {"cv_rmse_mean": float(np.mean(folds)), "cv_rmse_std": float(np.std(folds)), "cv_folds": len(folds)}

def predict_speed(model, X, repeats=3):
    """Prediction time in milliseconds per 1,000 rows (the fastest of a few runs, to ignore start-up noise)."""
    best = min(_timed_predict(model, X) for _ in range(repeats))
    return float(best / len(X) * 1e6)

def _timed_predict(model, X):
    t0 = time.perf_counter()
    model.predict(X)
    return time.perf_counter() - t0

def print_evaluation_metrics(metrics):
    print(LINE)
    print("Model Evaluation Metrics:")
    print(f"Mean Absolute Error (MAE): {metrics['MAE']:.4f}")
    print(f"Mean Squared Error (MSE): {metrics['MSE']:.4f}")
    print(f"Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f}")
    print(f"R² Score: {metrics['R²']:.4f}")
    print(f"Mean Absolute Percentage Error (MAPE): {metrics['MAPE']:.2f}%")
    print(f"Weighted Absolute Percentage Error (WAPE): {metrics['WAPE']:.2f}%")
    print(f"Median Absolute Error (MedAE): {metrics['MedAE']:.4f}")
    print(f"Bias: {metrics['Bias']:.4f}")
    print(LINE + "\n")

# ─────────────────────────────────────────────
# 1b. PRETTY PRINTING OF RESULTS
# ─────────────────────────────────────────────
BASELINE_KEY = "linear_regression"   # the baseline has one model only (no default / tuned pair)
MODEL_LABELS = {
    "linear_regression": "Linear Regression (baseline)",
    "svr": "SVR (RBF kernel)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
}
METRIC_ORDER = ["MAE", "MSE", "RMSE", "R²", "MAPE", "WAPE", "MedAE", "Bias"]
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE", "MAPE", "WAPE", "MedAE"}   # R² is higher-is-better, Bias is best when closest to 0
METRIC_FORMAT = {
    "MAE": "{:,.3f}", "MSE": "{:,.3f}", "RMSE": "{:,.3f}",
    "R²": "{:.4f}", "MAPE": "{:.2f}%", "WAPE": "{:.2f}%", "MedAE": "{:,.3f}", "Bias": "{:+,.3f}",
}

def _label(model_name):
    return MODEL_LABELS.get(model_name, model_name)

def _fmt(metric, value):
    return METRIC_FORMAT[metric].format(value)

def _print_table(headers, rows, left_cols=1):
    # Plain-text table: first `left_cols` columns left-aligned, the rest right-aligned
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    def line(cells):
        return "  ".join(str(c).ljust(w) if i < left_cols else str(c).rjust(w)
                         for i, (c, w) in enumerate(zip(cells, widths)))
    print(line(headers))
    print("  ".join("─" * w for w in widths))
    for r in rows:
        print(line(r))

def _pct_change(old, new):
    return (new - old) / abs(old) * 100 if old else float("nan")

def compare_model_results(base_results, tuned_results, split="test_metrics"):
    # base_results / tuned_results are the dicts returned by the train_*_base / train_*_tuned functions.
    # Prints one table per model: default vs tuned, on the train and test sets side by side.
    data = {}
    for model_name in base_results:
        base, tuned = base_results[model_name], tuned_results[model_name]
        print(LINE)
        print(f"{_label(model_name)} - default vs tuned")
        print(LINE)
        rows = [[m,
                 _fmt(m, base["train_metrics"][m]), _fmt(m, base["test_metrics"][m]),
                 _fmt(m, tuned["train_metrics"][m]), _fmt(m, tuned["test_metrics"][m])]
                for m in METRIC_ORDER]
        _print_table(["Metric", "Default train", "Default test", "Tuned train", "Tuned test"], rows)

        rmse_change = _pct_change(base["test_metrics"]["RMSE"], tuned["test_metrics"]["RMSE"])
        r2_gap = tuned["train_metrics"]["R²"] - tuned["test_metrics"]["R²"]
        print(f"\nTest RMSE change from tuning : {rmse_change:+.1f}% ({'better' if rmse_change < 0 else 'worse'})")
        print(f"Tuned R² gap (train - test)  : {r2_gap:.4f}  (large gap = overfitting)")
        if "best_params" in tuned:
            print(f"Best parameters              : {tuned['best_params']}")
        print()

        data[f"{model_name} (Default)"] = base[split]
        data[f"{model_name} (Tuned)"] = tuned[split]
    comparison_df = pd.DataFrame(data)
    comparison_df.index.name = "Metric"
    return comparison_df

def print_single_model_results(model_name, results):
    # Same layout as compare_model_results, for a model with one version only (the Linear Regression baseline):
    # one table with the train and test metrics side by side.
    r = results[model_name]
    print(LINE)
    print(f"{_label(model_name)} - train vs test")
    print(LINE)
    rows = [[m, _fmt(m, r["train_metrics"][m]), _fmt(m, r["test_metrics"][m])] for m in METRIC_ORDER]
    _print_table(["Metric", "Train", "Test"], rows)
    r2_gap = r["train_metrics"]["R²"] - r["test_metrics"]["R²"]
    print(f"\nR² gap (train - test)  : {r2_gap:.4f}  (large gap = overfitting)")
    print()

def compare_all_models(all_results, output_dir=None, rank_by="RMSE"):
    # all_results = {model_name: {"default": {...train_metrics/test_metrics...}, "tuned": {...}}}
    # Prints a final league table of every model (tuned versions, test set), best first.
    # The baseline (all_results["linear_regression"]["baseline"]) is not ranked: the other models are compared against it
    baseline = all_results.get(BASELINE_KEY, {}).get("baseline")
    all_results = {k: v for k, v in all_results.items() if k != BASELINE_KEY}
    if not all_results:
        print("No model results to compare.")
        return None

    names = sorted(all_results, key=lambda n: all_results[n]["tuned"]["test_metrics"][rank_by])
    print("\n" + "═" * 100)
    print("MODEL COMPARISON - tuned models, evaluated on the test set")
    print("═" * 100)
    rows = []
    for rank, n in enumerate(names, 1):
        t = all_results[n]["tuned"]
        rows.append([rank, _label(n)] + [_fmt(m, t["test_metrics"][m]) for m in METRIC_ORDER]
                    + [_fmt("R²", t["train_metrics"]["R²"])])
    _print_table(["Rank", "Model"] + METRIC_ORDER + ["Train R²"], rows, left_cols=2)
    print(f"\nRanked by test {rank_by} (lower is better). Train R² is shown to help spot overfitting.")

    # Best model per metric
    print("\nBest model per metric:")
    for m in METRIC_ORDER:
        if m in LOWER_IS_BETTER:
            best = min(names, key=lambda n: all_results[n]["tuned"]["test_metrics"][m])
        elif m == "Bias":
            best = min(names, key=lambda n: abs(all_results[n]["tuned"]["test_metrics"][m]))
        else:
            best = max(names, key=lambda n: all_results[n]["tuned"]["test_metrics"][m])
        print(f"  {m:<5}: {_label(best)} ({_fmt(m, all_results[best]['tuned']['test_metrics'][m])})")

    # Did tuning help?
    print("\nEffect of tuning (test RMSE):")
    tune_rows = []
    for n in names:
        d = all_results[n]["default"]["test_metrics"]["RMSE"]
        t = all_results[n]["tuned"]["test_metrics"]["RMSE"]
        tune_rows.append([_label(n), f"{d:,.3f}", f"{t:,.3f}", f"{_pct_change(d, t):+.1f}%"])
    _print_table(["Model", "Default", "Tuned", "Change"], tune_rows)

    # Does every model beat the Linear Regression baseline?
    if baseline:
        b = baseline["test_metrics"][rank_by]
        print(f"\nBaseline check - does each model beat Linear Regression? (test {rank_by}, baseline = {_fmt(rank_by, b)})")
        check_rows = []
        for n in names:
            d = all_results[n]["default"]["test_metrics"][rank_by]
            t = all_results[n]["tuned"]["test_metrics"][rank_by]
            check_rows.append([_label(n), f"{d:,.3f}", f"{t:,.3f}", f"{_pct_change(b, t):+.1f}%",
                               "yes" if t < b else "NO - not better than the baseline"])
        _print_table(["Model", "Default", "Tuned", "Tuned vs baseline", "Beats baseline?"], check_rows)
        not_better = [_label(n) for n in names if all_results[n]["tuned"]["test_metrics"][rank_by] >= b]
        if not_better:
            print(f"WARNING: {', '.join(not_better)} did not beat the baseline; a simple linear model is as good, so the extra complexity is not justified.")
    else:
        print("\n(No Linear Regression baseline results, so the baseline check is skipped.)")

    winner = names[0]
    w = all_results[winner]["tuned"]["test_metrics"]
    print(f"\nBest overall: {_label(winner)} (test {rank_by} {_fmt(rank_by, w[rank_by])}, R² {w['R²']:.4f})")

    # The league table is ranked on the test set, so check that the winner is not just lucky on it:
    # cross-validation on the training data is the fair way to choose, the test set is for the final score.
    cv_scores = {n: all_results[n]["tuned"].get("cv", {}).get("cv_rmse_mean") for n in names}
    if all(v is not None for v in cv_scores.values()):
        cv_best = min(cv_scores, key=cv_scores.get)
        if cv_best == winner:
            print(f"Selection check: {_label(winner)} also has the lowest cross-validation RMSE ({cv_scores[winner]:.3f}), "
                  "so the choice does not depend on the test set alone.")
        else:
            print(f"Selection check: the lowest cross-validation RMSE is {_label(cv_best)} ({cv_scores[cv_best]:.3f}), not "
                  f"{_label(winner)} ({cv_scores[winner]:.3f}). The test-set ranking may be partly luck, so report both.")
    print("═" * 100 + "\n")

    # Numeric table (default + tuned, train + test) for saving
    records = []
    for n in names:
        for version in ("default", "tuned"):
            for split in ("train", "test"):
                records.append({"Model": _label(n), "Version": version, "Split": split,
                                **all_results[n][version][f"{split}_metrics"]})
    if baseline:
        for split in ("train", "test"):
            records.append({"Model": _label(BASELINE_KEY), "Version": "baseline", "Split": split,
                            **baseline[f"{split}_metrics"]})
    df = pd.DataFrame(records)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "model_comparison.csv")
        df.to_csv(csv_path, index=False)
        print(f"Comparison table saved to {csv_path}")
        try:
            matplotlib.use("Agg")
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
            labels = [_label(n) for n in names]
            for ax, m in zip(axes, ["MAE", "RMSE", "R²"]):
                vals = [all_results[n]["tuned"]["test_metrics"][m] for n in names]
                bars = ax.bar(labels, vals, color="#4C78A8")
                ax.bar_label(bars, labels=[_fmt(m, v) for v in vals], fontsize=8)
                ax.set_title(f"Test {m}")
                if baseline:
                    ax.axhline(baseline["test_metrics"][m], color="#E8A838", linestyle="--", label="Linear Regression baseline")
                    ax.legend(fontsize=7)
                ax.tick_params(axis="x", rotation=20)
            fig.suptitle("Tuned model comparison (test set)")
            plot_path = os.path.join(output_dir, "model_comparison.png")
            save_plot(fig, plot_path)
            print(f"Comparison plot saved to {plot_path}")
        except Exception as e:
            plt.close("all")
            print(f"[WARN] Could not create comparison plot: {e}")
    return df

# ─────────────────────────────────────────────
# 2. GRAPH PLOTS
# ─────────────────────────────────────────────
def actual_vs_predicted_plot(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, alpha=0.5)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    ax.set_xlabel('Actual Values')
    ax.set_ylabel('Predicted Values')
    ax.set_title('Actual vs Predicted Values')
    return fig, ax

def residuals_plot(y_true, y_pred):
    residuals = y_pred - y_true
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.5)
    ax.axhline(0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Predicted Values')
    ax.set_ylabel('Residuals')
    ax.set_title('Residuals vs Predicted Values')
    return fig, ax

def feature_importance_plot(feature_importances, feature_names, title='Feature Importances'):
    fig, ax = plt.subplots(figsize=(10, 6))
    indices = np.argsort(feature_importances)[::-1]
    ax.bar(range(len(feature_importances)), feature_importances[indices], align='center')
    ax.set_xticks(range(len(feature_importances)))
    ax.set_xticklabels(np.array(feature_names)[indices], rotation=90)
    ax.set_title(title)
    ax.set_ylabel('Importance')
    return fig, ax

def permutation_importance_plot(perm_importances, feature_names, title='Permutation Importances'):
    fig, ax = plt.subplots(figsize=(10, 6))
    indices = np.argsort(perm_importances)[::-1]
    ax.bar(range(len(perm_importances)), perm_importances[indices], align='center')
    ax.set_xticks(range(len(perm_importances)))
    ax.set_xticklabels(np.array(feature_names)[indices], rotation=90)
    ax.set_title(title)
    ax.set_ylabel('Importance')
    return fig, ax

def plot_learning_curve(train_sizes, train_scores, test_scores):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color='r', label='Training score')
    ax.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color='g', label='Cross-validation score')
    ax.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                    np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color='r')
    ax.fill_between(train_sizes, np.mean(test_scores, axis=1) - np.std(test_scores, axis=1),
                    np.mean(test_scores, axis=1) + np.std(test_scores, axis=1), alpha=0.1, color='g')
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('Score')
    ax.set_title('Learning Curve')
    ax.legend(loc='best')
    return fig, ax

def training_validation_curve_plot(param_range, train_scores, val_scores, param_name):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(param_range, np.mean(train_scores, axis=1), 'o-', color='r', label='Training score')
    ax.plot(param_range, np.mean(val_scores, axis=1), 'o-', color='g', label='Validation score')
    ax.fill_between(param_range, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                    np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color='r')
    ax.fill_between(param_range, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                    np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1, color='g')
    if min(param_range) > 0 and max(param_range) / min(param_range) >= 100:
        ax.set_xscale('log')
    ax.set_xlabel(param_name)
    ax.set_ylabel('Score')
    ax.set_title(f'Training and Validation Curve for {param_name}')
    ax.legend(loc='best')
    return fig, ax

def loss_curve_plot(train_losses, val_losses, xlabel='Epochs', ylabel='Loss'):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(train_losses, label='Training Loss', color='r')
    if val_losses is not None:
        ax.plot(val_losses, label='Validation Loss', color='g')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title('Loss Curve')
    ax.legend(loc='best')
    return fig, ax

def error_analysis_plot(y_true, y_pred, features, meta):
    # Where does the model go wrong? Over time, per product category and with / without a promotion.
    # `features` = the test inputs as a DataFrame, `meta` = the test Date / stock columns (same row order).
    df = pd.DataFrame({
        "Date": pd.to_datetime(meta["Date"]).values,
        "actual": np.asarray(y_true),
        "predicted": np.asarray(y_pred),
    })
    df["abs_error"] = (df["actual"] - df["predicted"]).abs()
    df["Promotion"] = features["Promotion"].map({0: "No promotion", 1: "Promotion"}).values
    cat_cols = [c for c in features.columns if c.startswith("Product_Category_")]
    df["Category"] = features[cat_cols].idxmax(axis=1).str.replace("Product_Category_", "", regex=False).values

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    daily = df.groupby("Date")[["actual", "predicted"]].mean()
    axes[0].plot(daily.index, daily["actual"], label="Actual", color="g")
    axes[0].plot(daily.index, daily["predicted"], label="Predicted", color="r", alpha=0.8)
    axes[0].set_title("Average daily Units_Sold (test period)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(loc="best")
    df.groupby("Category")["abs_error"].mean().plot.bar(ax=axes[1], color="#4C78A8")
    axes[1].set_title("MAE by product category")
    axes[1].set_xlabel("")
    df.groupby("Promotion")["abs_error"].mean().plot.bar(ax=axes[2], color="#4C78A8", rot=0)
    axes[2].set_title("MAE with / without promotion")
    axes[2].set_xlabel("")
    return fig, axes

def group_importances(values, names):
    # One-hot columns (e.g. Product_Category_Toys) are added back together into their original feature
    grouped = {}
    for value, name in zip(np.asarray(values), names):
        key = next((c for c in CAT_COLS if str(name).startswith(c + "_")), name)
        grouped[key] = grouped.get(key, 0) + value
    return np.array(list(grouped.values())), np.array(list(grouped.keys()))

# ─────────────────────────────────────────────
# 3. SHARED HELPER FUNCTIONS
# ─────────────────────────────────────────────
def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    plt.close(fig)

def save_model(model, model_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

def save_results(results, model_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, f"{model_name}_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4, default=lambda o: o.item() if hasattr(o, "item") else str(o))   # numpy numbers -> plain numbers
    print(f"Results saved to {results_path}")

def generate_model_plots(model, model_name, X_train, y_train, X_test, y_test, output_dir,
                         feature_names=None, importances=None, loss_curves=None,
                         validation_param=None, meta_test=None, slow_plots=True):
    
    matplotlib.use("Agg")  # save to files only, no GUI windows
    os.makedirs(output_dir, exist_ok=True)

    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(X_test))
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(np.asarray(X_train).shape[1])]
    feature_names = np.array(feature_names)

    def top_n(values, n=20):
        values = np.asarray(values)
        idx = np.argsort(values)[::-1][:n]
        return values[idx], feature_names[idx]

    def make(suffix, build):
        try:
            fig, _ = build()
            path = os.path.join(output_dir, f"{model_name}_{suffix}.png")
            save_plot(fig, path)
            print(f"Plot saved to {path}")
        except Exception as e:
            plt.close("all")
            print(f"[WARN] Could not create {suffix} plot for {model_name}: {e}")

    make("actual_vs_predicted", lambda: actual_vs_predicted_plot(y_true, y_pred))
    make("residuals", lambda: residuals_plot(y_true, y_pred))

    # Error analysis (over time, by category, by promotion) needs the test dates
    if meta_test is not None:
        test_features = pd.DataFrame(np.asarray(X_test), columns=feature_names)
        make("error_analysis", lambda: error_analysis_plot(y_true, y_pred, test_features, meta_test))

    if importances is not None:
        make("feature_importance", lambda: feature_importance_plot(*top_n(importances)))
        make("feature_importance_grouped", lambda: feature_importance_plot(
            *group_importances(importances, feature_names), title="Feature Importances (one-hot columns combined)"))

    perm_cache = {}   # permutation importance is slow, so it is computed once and used by both plots
    def perm_values():
        if "values" not in perm_cache:
            perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42,
                                          scoring="neg_mean_squared_error", n_jobs=1)
            perm_cache["values"] = perm.importances_mean
        return perm_cache["values"]
    make("permutation_importance", lambda: permutation_importance_plot(*top_n(perm_values())))
    make("permutation_importance_grouped", lambda: permutation_importance_plot(
        *group_importances(perm_values(), feature_names), title="Permutation Importances (one-hot columns combined)"))

    if slow_plots:
        def lc_plot():
            sizes, tr, te = learning_curve(clone(model), X_train, y_train, cv=CV_PLOTS, scoring="r2",
                                           train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=1)
            return plot_learning_curve(sizes, tr, te)
        make("learning_curve", lc_plot)

    if validation_param is not None:
        name, values = validation_param
        def vc_plot():
            tr, te = validation_curve(clone(model), X_train, y_train, param_name=name,
                                      param_range=values, cv=CV_PLOTS, scoring="r2", n_jobs=1)
            return training_validation_curve_plot(values, tr, te, name)
        make(f"validation_curve_{name}", vc_plot)

    if loss_curves is not None:
        make("loss_curve", lambda: loss_curve_plot(*loss_curves))