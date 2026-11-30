import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
S
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, validation_curve
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
OUT_DIR = HERE / "outputs"
if str(ROOT_DIR / "src" / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src" / "backend"))
from data_modeling import DATE_COL, STOCK_COLS, TARGET, TEST_FILE, TRAIN_FILE   # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

LINE = "─" * 60
SEED = 42
CV_SPLITS = 5
ENSEMBLE_SIZE = 5
WALK_FORWARD_BLOCKS = 4
RANDOM_ITER = 40
DEPTH_RANGE = [2, 3, 5, 7, 9]
BLUE, ORANGE, GREY, GREEN, RED = "#3B5BDB", "#F5A524", "#8A94A6", "#22A27B", "#E5484D"
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})

# Grid = the original 12 combinations. Random = wider space including regularisation, cheaper than a full grid.
PARAM_GRID = {"n_estimators": [100, 300], "max_depth": [3, 5, 7], "learning_rate": [0.05, 0.1]}
PARAM_DISTRIBUTIONS = {
    "n_estimators": randint(100, 800),
    "learning_rate": loguniform(0.01, 0.3),
    "max_depth": randint(2, 9),
    "min_child_weight": loguniform(1, 30),
    "subsample": uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.5, 0.5),
    "gamma": uniform(0, 5),
    "reg_alpha": loguniform(1e-3, 10),
    "reg_lambda": loguniform(1e-2, 30),
}
XGB_DEFAULTS = {"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1, "subsample": 1.0,
                "colsample_bytree": 1.0, "gamma": 0.0, "reg_alpha": 0.0, "reg_lambda": 1.0}


# ─────────────────────────────────────────────
# 1. DATA AND HELPERS
# ─────────────────────────────────────────────
def load_model_data():
    """Read the pipeline's train.csv / test.csv and check that the split is a clean time-based one."""
    for f in (TRAIN_FILE, TEST_FILE):
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found. Run `python src/backend/pipeline.py --skip-modeling` first.")
    train = pd.read_csv(TRAIN_FILE, parse_dates=[DATE_COL])
    test = pd.read_csv(TEST_FILE, parse_dates=[DATE_COL])

    # Inventory_Level, Transaction_ID and Product_ID are not inputs (Inventory_Level would leak the answer)
    non_features = [TARGET, DATE_COL] + STOCK_COLS
    features = [c for c in train.columns if c not in non_features]
    if features != [c for c in test.columns if c not in non_features]:
        raise ValueError("train.csv and test.csv have different feature columns; re-run the pipeline.")
    if not train[DATE_COL].is_monotonic_increasing:      # TimeSeriesSplit assumes rows are in date order
        raise ValueError("train.csv is not sorted by date; CV folds would not respect time order.")
    if train[DATE_COL].max() >= test[DATE_COL].min():
        raise ValueError("train and test dates overlap; the test score would be too optimistic.")
    meta_test = test[[DATE_COL, "Transaction_ID", "Product_ID"]].reset_index(drop=True)
    return train[features], train[TARGET], test[features], test[TARGET], meta_test


def _to_float32(X):
    return np.asarray(X, dtype=np.float32)


def _py(o):
    """Numpy numbers to plain Python so they can be saved as JSON."""
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    return o.item() if hasattr(o, "item") else o


def full_metrics(y, pred):
    """MAE, MSE, RMSE, R2 plus WAPE (error as a share of units sold) and bias (negative = under-prediction)."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    mse = float(np.mean(err ** 2))
    return {"mae": float(np.mean(np.abs(err))), "mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y, pred)), "wape": float(np.abs(err).sum() / max(y.sum(), 1e-9)),
            "bias": float(err.mean())}


def new_model(params=None, **extra):
    """Every model is built here, so default and tuned differ only by the tuned settings."""
    return XGBRegressor(**{"random_state": SEED, "n_jobs": -1, **(params or {}), **extra})


def cv_scores(params, X, y, n_splits=CV_SPLITS):
    """Time-series CV: each fold trains on the past and validates on the next block."""
    rows = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        rows.append(full_metrics(y[va], new_model(params).fit(X[tr], y[tr]).predict(X[va])))
    cv = pd.DataFrame(rows)
    out = {f"cv_{k}_{s}": float(getattr(cv[k], s)()) for k in ("mae", "rmse", "r2") for s in ("mean", "std")}
    out["cv_rmse_folds"] = [float(v) for v in cv["rmse"]]
    return out


# ─────────────────────────────────────────────
# 2. BEFORE (default) AND AFTER (tuned)
# ─────────────────────────────────────────────
def train_xgboost_base(X_train, y_train):
    """BEFORE tuning: XGBoost with its default settings."""
    return new_model().fit(X_train, y_train)


def train_xgboost_tuned(X_train, y_train, search="grid", n_iter=RANDOM_ITER, cv_splits=CV_SPLITS):
    """AFTER tuning: returns the fitted search (best_estimator_, best_params_, cv_results_).
    TimeSeriesSplit instead of K-fold, so the search never trains on future rows to predict past ones."""
    cv = TimeSeriesSplit(n_splits=cv_splits)
    if search == "random":
        s = RandomizedSearchCV(new_model(), PARAM_DISTRIBUTIONS, n_iter=n_iter, cv=cv,
                               scoring="neg_mean_squared_error", random_state=SEED)
    else:
        s = GridSearchCV(new_model(), PARAM_GRID, cv=cv, scoring="neg_mean_squared_error")
    return s.fit(X_train, y_train)


def describe_stage(model, params, X_tr, y_tr, X_te, y_te, cv_splits, seconds):
    """Everything recorded for one model; used for both default and tuned so they are comparable."""
    train_m, test_m = full_metrics(y_tr, model.predict(X_tr)), full_metrics(y_te, model.predict(X_te))
    return {"train": train_m, "test": test_m,
            "overfit_ratio": test_m["rmse"] / max(train_m["rmse"], 1e-9),    # test RMSE / train RMSE, 1 = no over-fitting
            **cv_scores(params, X_tr, y_tr, cv_splits), "params": _py(params), "seconds": round(seconds, 1)}


def reference_models(X_tr, y_tr, X_te, y_te):
    tree = DecisionTreeRegressor(max_depth=6, random_state=SEED).fit(X_tr, y_tr)
    return {"mean_predictor": full_metrics(y_te, np.full(len(y_te), y_tr.mean())),
            "single_decision_tree": full_metrics(y_te, tree.predict(X_te))}


def ensemble_of_best_settings(search, X_tr, y_tr, X_te, y_te, k=ENSEMBLE_SIZE):
    """Average the k best settings (ranked by CV, not by test)."""
    ranked = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(k)
    members = [_py(p) for p in ranked["params"]]
    avg = np.mean([new_model(p).fit(X_tr, y_tr).predict(X_te) for p in members], axis=0)
    return {"members": len(members), "member_params": members, "test": full_metrics(y_te, avg)}, avg


def param_changes(default_model, best_params):
    actual = default_model.get_params()      # unset values come back as None, so fall back to the documented defaults
    return pd.DataFrame([{"parameter": k, "default": actual.get(k) if actual.get(k) is not None else XGB_DEFAULTS.get(k),
                          "tuned": v} for k, v in best_params.items()])


def improvement_table(before, after):
    rows = {}
    for k in ("mae", "mse", "rmse", "r2", "wape", "bias"):
        b, a = before[k], after[k]
        rows[k] = {"default": b, "tuned": a, "change": a - b, "change_pct": (a - b) / abs(b) * 100 if b else None}
    return rows


# ─────────────────────────────────────────────
# 3. ERROR ANALYSIS AND ROBUSTNESS
# ─────────────────────────────────────────────
def demand_band_table(y, preds):
    """Error by actual demand quarter; shows whether very high or very low sales days are the hard ones."""
    groups = ["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    band = pd.qcut(pd.Series(y).rank(method="first"), 4, labels=groups).astype(str).to_numpy()
    rows = []
    for name, p in preds.items():
        for g in groups:
            idx = np.where(band == g)[0]
            rows.append({"segment": "Actual demand band", "group": g, "model": name, "n": len(idx),
                         "mean_actual": float(y[idx].mean()), **full_metrics(y[idx], p[idx])})
    return pd.DataFrame(rows)


def error_summary(y, pred):
    err = pred - y
    return {"share_under_predicted": float((err < 0).mean()), "within_5_units": float((np.abs(err) <= 5).mean()),
            "within_20_percent": float((np.abs(err) <= 0.2 * np.maximum(y, 1e-9)).mean())}


def walk_forward(params, X_tr, y_tr, X_te, y_te, static_pred, meta_test):
    """Cut the test period into blocks of whole days. For each block, retrain on train + all earlier test days
    and compare with the model trained once. The first block has no earlier test data, so both are the same."""
    dates = meta_test[DATE_COL].to_numpy()
    rows = []
    for k, block in enumerate(np.array_split(np.unique(dates), WALK_FORWARD_BLOCKS), start=1):
        in_block, past = np.isin(dates, block), dates < block.min()
        m = new_model(params).fit(np.vstack([X_tr, X_te[past]]), np.concatenate([y_tr, y_te[past]]))
        rows.append({"block": k, "from": str(pd.Timestamp(block.min()).date()), "to": str(pd.Timestamp(block.max()).date()),
                     "n": int(in_block.sum()), "retrained": full_metrics(y_te[in_block], m.predict(X_te[in_block])),
                     "static": full_metrics(y_te[in_block], static_pred[in_block])})
    return rows


# ─────────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────────
def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name)
    plt.close(fig)


def plot_before_after_metrics(c):
    names = ["Default\n(before)", "Tuned\n(after)", "Ensemble"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, k in zip(axes, ["mae", "rmse", "r2", "wape"]):
        vals = [c["default"]["test"][k], c["tuned"]["test"][k], c["ensemble"]["test"][k]]
        ax.bar(names, vals, color=[GREY, BLUE, ORANGE])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}" if k in ("r2", "wape") else f"{v:.2f}", ha="center", va="bottom")
        ax.set_title({"r2": "R² (higher is better)", "wape": "WAPE (lower is better)"}.get(k, f"{k.upper()} (lower is better)"))
        ax.set_ylim(min(0, min(vals) * 1.2), max(vals) * 1.18)
    fig.suptitle("Test-period scores: before vs after tuning")
    _save(fig, "before_after_metrics.png")


def plot_predicted_vs_actual(c):
    y = c["y"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, (name, p, col) in zip(axes, [("Default (before)", c["pred_default"], GREY), ("Tuned (after)", c["pred_tuned"], BLUE)]):
        ax.scatter(y, p, s=4, alpha=0.25, color=col)
        lim = max(y.max(), p.max())
        ax.plot([0, lim], [0, lim], color=RED, lw=1, label="perfect prediction")
        ax.set(xlabel="Actual units sold", title=f"{name}: R² {r2_score(y, p):.3f}")
        ax.legend()
    axes[0].set_ylabel("Predicted units sold")
    _save(fig, "before_after_predicted_vs_actual.png")


def plot_residuals(c):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, p, col in [("Default", c["pred_default"], GREY), ("Tuned", c["pred_tuned"], BLUE)]:
        r = p - c["y"]
        ax.hist(r, bins=60, alpha=0.6, color=col, label=f"{name}: mean {r.mean():+.2f}, std {r.std():.2f}")
    ax.axvline(0, color=RED, lw=1)
    ax.set(title="Residuals (predicted − actual)", xlabel="Units")
    ax.legend()
    _save(fig, "before_after_residuals.png")


def plot_overfitting(c):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    x = np.arange(2)
    tr = [c[s]["train"]["rmse"] for s in ("default", "tuned")]
    te = [c[s]["test"]["rmse"] for s in ("default", "tuned")]
    ax.bar(x - 0.2, tr, 0.4, label="Train RMSE", color=GREEN)
    ax.bar(x + 0.2, te, 0.4, label="Test RMSE", color=ORANGE)
    for i in range(2):
        ax.text(i - 0.2, tr[i], f"{tr[i]:.1f}", ha="center", va="bottom")
        ax.text(i + 0.2, te[i], f"{te[i]:.1f}", ha="center", va="bottom")
    ax.set_xticks(x, ["Default (before)", "Tuned (after)"])
    ax.set(ylabel="RMSE", title="Over-fitting gap (train vs test)")
    ax.legend()
    _save(fig, "before_after_overfitting.png")


def plot_cv_folds(c):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name, key, col in [("Default (before)", "default", GREY), ("Tuned (after)", "tuned", BLUE)]:
        f = c[key]["cv_rmse_folds"]
        ax.plot(range(1, len(f) + 1), f, marker="o", color=col, label=f"{name}: {np.mean(f):.2f} ± {np.std(f):.2f}")
    ax.set_xticks(range(1, len(c["default"]["cv_rmse_folds"]) + 1))
    ax.set(xlabel="Time-series CV fold (later = more training data)", ylabel="Validation RMSE",
           title="Cross-validation on the training period")
    ax.legend()
    _save(fig, "before_after_cv_folds.png")


def plot_training_curves(c):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, key, col in [("Default", "default_evals", GREY), ("Tuned", "tuned_evals", BLUE)]:
        ax.plot(c[key]["validation_0"]["rmse"], color=col, ls="--", label=f"{name} train")
        ax.plot(c[key]["validation_1"]["rmse"], color=col, label=f"{name} test")
    ax.set(xlabel="Boosting round (tree)", ylabel="RMSE", title="Learning curves (test curve for plotting only)")
    ax.legend()
    _save(fig, "before_after_training_curves.png")


def plot_validation_curve(c):
    d = c["depth_curve"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(d["depth"], d["train_rmse"], marker="o", color=GREEN, label="Train")
    ax.plot(d["depth"], d["cv_rmse"], marker="o", color=BLUE, label="Time-series CV")
    ax.set_xticks(d["depth"])
    ax.set(xlabel="max_depth (other settings as tuned)", ylabel="RMSE", title="Validation curve: tree depth")
    ax.legend()
    _save(fig, "validation_curve_max_depth.png")


def plot_demand_band(c):
    t, groups = c["bands"], ["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for off, m, col in ((-0.2, "default", GREY), (0.2, "tuned", BLUE)):
        ax.bar(np.arange(4) + off, t[t["model"] == m].set_index("group").loc[groups, "mae"], 0.4, label=m.capitalize(), color=col)
    ax.set_xticks(range(4), groups)
    ax.set(ylabel="MAE", title="Error by actual demand level (Q1 = quietest, Q4 = busiest)")
    ax.legend()
    _save(fig, "before_after_error_by_demand.png")


def plot_feature_importance(c):
    imp = c["importance"].sort_values("tuned_gain").tail(12)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(imp))
    ax.barh(y + 0.2, imp["tuned_gain"], 0.4, color=BLUE, label="Tuned")
    ax.barh(y - 0.2, imp["default_gain"], 0.4, color=GREY, label="Default")
    ax.set_yticks(y, imp.index)
    ax.set(title="Feature importance (gain)")
    ax.legend()
    _save(fig, "before_after_feature_importance.png")


def plot_search_spread(c):
    rmse = np.sqrt(-c["search_results"]["mean_test_score"].sort_values(ascending=False).to_numpy())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(range(1, len(rmse) + 1), rmse, marker="o", ms=3, color=BLUE, label="CV RMSE of each setting tried")
    ax.axhline(c["default"]["cv_rmse_mean"], color=GREY, ls="--", label=f"Default settings ({c['default']['cv_rmse_mean']:.2f})")
    ax.set(xlabel="Settings tried (best to worst)", ylabel="CV RMSE",
           title=f"Why tuning matters: best {rmse.min():.2f} vs worst {rmse.max():.2f}")
    ax.legend()
    _save(fig, "tuning_search_spread.png")


def plot_walk_forward(c):
    wf = c["walk_forward"]
    x = np.arange(len(wf))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(x - 0.2, [w["static"]["rmse"] for w in wf], 0.4, label="Trained once (train period)", color=GREY)
    ax.bar(x + 0.2, [w["retrained"]["rmse"] for w in wf], 0.4, label="Retrained before each block", color=BLUE)
    ax.set_xticks(x, [f"{w['from'][:7]}\n→ {w['to'][:7]}" for w in wf])
    ax.set(ylabel="RMSE", title="Does the tuned model adapt over time? (walk-forward)")
    ax.legend()
    _save(fig, "walk_forward.png")


PLOTS = [plot_before_after_metrics, plot_predicted_vs_actual, plot_residuals, plot_overfitting, plot_cv_folds,
         plot_training_curves, plot_validation_curve, plot_demand_band, plot_feature_importance,
         plot_search_spread, plot_walk_forward]


def plot_all(ctx):
    """A figure that fails is skipped with a message; the numbers are saved anyway."""
    for fn in PLOTS:
        try:
            fn(ctx)
        except Exception as err:
            plt.close("all")
            print(f"   ({fn.__name__} skipped: {err})")


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────
def train_xgboost(search="grid", n_iter=RANDOM_ITER, quick=False):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_splits = CV_SPLITS
    if quick:
        cv_splits, n_iter = 3, 6

    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    feature_names = list(X_train.columns)
    X_tr, X_te = _to_float32(X_train), _to_float32(X_test)    # plain arrays avoid XGBoost's pandas path
    y_tr, y_te = np.asarray(y_train, float), np.asarray(y_test, float)
    print(f"Data: {len(y_tr):,} train rows, {len(y_te):,} test rows, {X_tr.shape[1]} model inputs.")

    # BEFORE tuning
    print(LINE + "\n1. BEFORE tuning: default XGBoost")
    t = time.time()
    default_model = train_xgboost_base(X_tr, y_tr)
    default = describe_stage(default_model, {}, X_tr, y_tr, X_te, y_te, cv_splits, time.time() - t)
    print(f"   test MAE {default['test']['mae']:.3f}  RMSE {default['test']['rmse']:.3f}  R2 {default['test']['r2']:.4f} | "
          f"CV RMSE {default['cv_rmse_mean']:.3f} ± {default['cv_rmse_std']:.3f} | "
          f"train RMSE {default['train']['rmse']:.3f} (test/train = {default['overfit_ratio']:.2f}x)")
    ref = reference_models(X_tr, y_tr, X_te, y_te)
    for k, v in ref.items():
        print(f"   reference {k:<22} MAE {v['mae']:.3f}  RMSE {v['rmse']:.3f}  R2 {v['r2']:.4f}")

    # Tuning
    print(LINE + f"\n2. Tuning ({search} search, {cv_splits}-fold time-series CV)")
    t = time.time()
    xgb_search = train_xgboost_tuned(X_tr, y_tr, search, n_iter, cv_splits)
    tune_seconds = time.time() - t
    best_xgb, best = xgb_search.best_estimator_, _py(xgb_search.best_params_)
    print(f"   Best settings: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()})}")

    # AFTER tuning
    print(LINE + "\n3. AFTER tuning")
    tuned = describe_stage(best_xgb, best, X_tr, y_tr, X_te, y_te, cv_splits, tune_seconds)
    print(f"   test MAE {tuned['test']['mae']:.3f}  RMSE {tuned['test']['rmse']:.3f}  R2 {tuned['test']['r2']:.4f} | "
          f"CV RMSE {tuned['cv_rmse_mean']:.3f} ± {tuned['cv_rmse_std']:.3f} | "
          f"train RMSE {tuned['train']['rmse']:.3f} (test/train = {tuned['overfit_ratio']:.2f}x)")
    improvement = improvement_table(default["test"], tuned["test"])
    print(f"   Tuning effect on test RMSE: {default['test']['rmse']:.3f} -> {tuned['test']['rmse']:.3f} "
          f"({improvement['rmse']['change_pct']:+.1f}%), R2 {default['test']['r2']:.4f} -> {tuned['test']['r2']:.4f}")
    ensemble, ens_pred = ensemble_of_best_settings(xgb_search, X_tr, y_tr, X_te, y_te)
    print(f"   Ensemble of the best {ensemble['members']} settings: RMSE {ensemble['test']['rmse']:.3f}  "
          f"R2 {ensemble['test']['r2']:.4f} (single tuned model RMSE {tuned['test']['rmse']:.3f})")

    # Error analysis and feature importance
    print(LINE + "\n4. Error analysis and feature importance")
    pred_default, pred_tuned = default_model.predict(X_te), best_xgb.predict(X_te)
    bands = demand_band_table(y_te, {"default": pred_default, "tuned": pred_tuned})
    errors = {"default": error_summary(y_te, pred_default), "tuned": error_summary(y_te, pred_tuned)}
    for name, e in errors.items():
        print(f"   {name:<8} under-predicted {e['share_under_predicted']:.0%} | within 5 units {e['within_5_units']:.0%} | "
              f"within 20% {e['within_20_percent']:.0%}")
    importance = pd.DataFrame({"default_gain": default_model.feature_importances_,
                               "tuned_gain": best_xgb.feature_importances_}, index=feature_names)
    importance.index.name = "feature"
    print(importance.sort_values("tuned_gain", ascending=False).head(8).round(4).to_string())

    # Robustness
    print(LINE + "\n5. Robustness: walk-forward retraining over the test period")
    try:
        wf = walk_forward(best, X_tr, y_tr, X_te, y_te, pred_tuned, meta_test)
        for w in wf:
            print(f"   {w['from']} → {w['to']}: trained-once RMSE {w['static']['rmse']:.3f} | retrained RMSE {w['retrained']['rmse']:.3f}")
    except Exception as err:
        wf = []
        print(f"   (walk-forward skipped: {type(err).__name__}: {err})")

    # Curves for the plots only; the test curve is never used to choose anything
    evals = {}
    for key, params in (("default_evals", {}), ("tuned_evals", best)):
        m = new_model(params).fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_te, y_te)], verbose=False)
        evals[key] = m.evals_result()
    depth_curve = None
    try:
        tr_s, cv_s = validation_curve(new_model({k: v for k, v in best.items() if k != "max_depth"}), X_tr, y_tr,
                                      param_name="max_depth", param_range=DEPTH_RANGE, cv=TimeSeriesSplit(n_splits=cv_splits),
                                      scoring="neg_mean_squared_error")
        depth_curve = {"depth": DEPTH_RANGE, "train_rmse": np.sqrt(-tr_s.mean(axis=1)), "cv_rmse": np.sqrt(-cv_s.mean(axis=1))}
    except Exception as err:
        print(f"   (validation curve skipped: {type(err).__name__}: {err})")

    # Save (file names are read by xgboost_results.py)
    print(LINE + "\n6. Saving")
    cv_table = pd.DataFrame(xgb_search.cv_results_)
    cv_table["cv_rmse"] = np.sqrt(-cv_table["mean_test_score"])
    cv_table.to_csv(OUT_DIR / "tuning_trials.csv", index=False)
    importance.to_csv(OUT_DIR / "feature_importance.csv")
    bands.to_csv(OUT_DIR / "segment_errors.csv", index=False)
    param_changes(default_model, best).to_csv(OUT_DIR / "param_changes.csv", index=False)
    pd.DataFrame([{"block": w["block"], "from": w["from"], "to": w["to"], "n": w["n"],
                   "static_rmse": w["static"]["rmse"], "retrained_rmse": w["retrained"]["rmse"]} for w in wf]
                 ).to_csv(OUT_DIR / "walk_forward.csv", index=False)

    preds = meta_test.copy()
    preds["Units_Sold"], preds["pred_default"], preds["pred_tuned"], preds["pred_ensemble"] = y_te, pred_default, pred_tuned, ens_pred
    preds["error"] = pred_tuned - y_te
    preds["abs_error"] = preds["error"].abs()
    preds["abs_error_default"] = np.abs(pred_default - y_te)
    preds.to_csv(OUT_DIR / "predictions.csv", index=False)
    preds.sort_values("abs_error", ascending=False).head(50).to_csv(OUT_DIR / "worst_predictions.csv", index=False)
    (OUT_DIR / "best_params.json").write_text(json.dumps(best, indent=2))

    # The models were trained on arrays, so attach the column names (on copies) for the dashboard
    final, before = copy.deepcopy(best_xgb), copy.deepcopy(default_model)
    final.get_booster().feature_names = feature_names
    before.get_booster().feature_names = feature_names
    joblib.dump(final, OUT_DIR / "model.joblib", compress=3)
    joblib.dump(before, OUT_DIR / "model_default.joblib", compress=3)

    plot_all({"y": y_te, "pred_default": pred_default, "pred_tuned": pred_tuned, "default": default, "tuned": tuned,
              "ensemble": ensemble, "bands": bands, "importance": importance, "search_results": cv_table,
              "walk_forward": wf, "depth_curve": depth_curve, **evals})

    result = {
        "model": "XGBoost", "task": "regression", "target": TARGET, "quick_run": quick,
        "n_train": len(y_tr), "n_test": len(y_te), "features": feature_names, "n_model_inputs": len(feature_names),
        "validation": f"TimeSeriesSplit, {cv_splits} folds on the training period",
        "tuning": {"method": "RandomizedSearchCV" if search == "random" else "GridSearchCV", "settings_tried": len(cv_table),
                   "best_cv_rmse": float(cv_table["cv_rmse"].min()), "worst_cv_rmse": float(cv_table["cv_rmse"].max())},
        "reference": ref, "default": default, "tuned": tuned, "ensemble": ensemble, "improvement": improvement,
        "error_analysis": errors, "robustness": {"walk_forward": wf},
        "run": {"seed": SEED, "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M")},
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(_py(result), indent=2))
    print(f"   Saved to {OUT_DIR}  ({result['run']['seconds']:.0f}s in total)")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train, tune and compare (before vs after) the XGBoost demand regressor")
    ap.add_argument("--search", choices=["grid", "random"], default="grid")
    ap.add_argument("--iter", type=int, default=RANDOM_ITER, help="settings tried by --search random")
    ap.add_argument("--quick", action="store_true", help="fast smoke test; not for final results")
    a = ap.parse_args()
    train_xgboost(search=a.search, n_iter=a.iter, quick=a.quick)