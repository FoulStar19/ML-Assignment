import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import loguniform, norm
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error, mean_squared_error, median_absolute_error,r2_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
os.environ["PYTHONWARNINGS"] = "ignore,default:sklearn.exceptions.ConvergenceWarning"
LINE = "─" * 45
# SETTINGS
ROOT_DIR = (Path(os.environ["PROJECT_ROOT"]) if "PROJECT_ROOT" in os.environ
            else Path(__file__).resolve().parents[2])
for _p in (ROOT_DIR / "src" / "backend", ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from data_modeling import load_model_data, SEED
from data_transforming import DATE_COL, TARGET

MODEL_FILE = Path(__file__).resolve().parent / "mlp_model.joblib"
REPORT_DIR = Path(__file__).resolve().parent / "outputs"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
N_ITER_SEARCH = 30
N_ENSEMBLE = 5
N_BOOTSTRAP = 500

N_COMPARE = N_ITER_SEARCH
GROUP_PREFIXES = ["Product_Category_", "Store_Type_", "Weather_Condition_"]
PDP_FEATURES = ["Log_Effective_Price", "Customer_Footfall", "Marketing_Spend", "Month"]
FORBIDDEN_INPUTS = [TARGET, DATE_COL, "Transaction_ID", "Store_ID", "Product_ID", "Inventory_Level"]
LEAK_CORR = 0.90
METRICS_KEYS = ["schema_version", "model", "task", "target", "seed", "data", "base", "tuned", "cv","test_metrics", "bootstrap", "search_strategies", "family_comparison", "leakage_checks","artifacts"]

def leakage_check(X_train, y_train, X_test, meta_test):
    bad = [c for c in X_train.columns if c in FORBIDDEN_INPUTS or "units_sold" in c.lower()]
    if bad:
        raise ValueError(f"Leakage: these columns must not be model inputs: {bad}")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test inputs differ - the encoder was not fitted on train only")
    if not pd.to_datetime(meta_test[DATE_COL]).is_monotonic_increasing:
        raise ValueError("Test rows are not in date order")
    corr = X_train.corrwith(y_train).abs().sort_values(ascending=False)
    top, top_r = corr.index[0], float(corr.iloc[0])
    if top_r >= LEAK_CORR:
        raise ValueError(f"Leakage: {top} has |corr| {top_r:.2f} with {TARGET} - it looks like a copy of the target")
    print(f"Leakage check : OK - no target / ID / date / stock column among the inputs; train and test "
          f"columns match; strongest input is {top} (|corr| with target {top_r:.2f}, limit {LEAK_CORR}).")
    return {"forbidden_columns_in_inputs": [], "same_columns_train_test": True,"test_sorted_by_date": True, "max_abs_corr_with_target": round(top_r, 3),"max_corr_input": top, "corr_limit": LEAK_CORR}

def bayes_search(evaluate, space, n_total, n_init, seed):
    rng = np.random.default_rng(seed)
    names = list(space)
    def decode(u):
        p = {}
        for n, x in zip(names, u):
            kind = space[n]
            if kind[0] == "cat":
                p[n] = kind[1][min(int(x * len(kind[1])), len(kind[1]) - 1)]
            elif kind[0] == "log":
                p[n] = float(np.exp(np.log(kind[1]) + x * (np.log(kind[2]) - np.log(kind[1]))))
            else:
                p[n] = float(x)
        return p
    U, y, hist = [], [], []

    def run(u):
        p = decode(u)
        score = evaluate(p)
        U.append(u); y.append(score); hist.append((p, score))

    for _ in range(n_init):
        run(rng.random(len(names)))
    while len(hist) < n_total:
        gp = GaussianProcessRegressor(Matern(nu=2.5) + WhiteKernel(1e-2), normalize_y=True,n_restarts_optimizer=2, random_state=seed)
        gp.fit(np.array(U), np.array(y))
        cand = rng.random((2000, len(names)))
        mu, sd = gp.predict(cand, return_std=True)
        gain = min(y) - mu
        z = gain / np.maximum(sd, 1e-9)
        run(cand[np.argmax(gain * norm.cdf(z) + sd * norm.pdf(z))])
    return hist

def write_metrics_json(path, *, model, n_train, n_test, n_features, test_dates, base_params, tuned_params,search_desc, cv_rmse_base, cv_rmse_tuned, test_metrics, boot_ci, paired_ci,strategies, families, leakage, model_file, output_dir):
    doc = {
        "schema_version": 1, "model": model, "task": "regression", "target": TARGET, "seed": SEED,
        "data": {"n_train": int(n_train), "n_test": int(n_test), "n_features": int(n_features),"test_start": str(pd.to_datetime(test_dates).min().date()),"test_end": str(pd.to_datetime(test_dates).max().date())},
        "base": {"description": "untuned reference model", "params": base_params},
        "tuned": {"description": "final model after tuning", "search": search_desc, "params": tuned_params},
        "cv": {"scheme": "TimeSeriesSplit", "folds": N_SPLITS, "rmse_base": float(cv_rmse_base),"rmse_tuned": float(cv_rmse_tuned)},
        "test_metrics": test_metrics,
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "tuned_rmse_ci95": [float(boot_ci[0]), float(boot_ci[1])],
                      "paired_base_minus_tuned_ci95": [float(paired_ci[0]), float(paired_ci[1])],"tuning_gain_significant": bool(paired_ci[0] > 0)},
        "search_strategies": strategies,
        "family_comparison": families,
        "leakage_checks": leakage,
        "artifacts": {"model_file": str(model_file), "output_dir": str(output_dir)},
    }
    missing = [k for k in METRICS_KEYS if k not in doc]
    assert not missing, f"metrics.json is missing keys {missing}"
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=2, default=str)

# HELPERS
def decode_group(X, prefix):
    cols = [c for c in X.columns if c.startswith(prefix)]
    return X[cols].idxmax(axis=1).str.replace(prefix, "", regex=False)

def score_all(y_true, y_pred):
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    y_true = np.asarray(y_true, dtype=float)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MedAE": median_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "sMAPE_%": 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)),
        "Bias": float(np.mean(y_pred - y_true)),
    }

def make_model(hidden=(64, 32), activation="relu", alpha=1e-4, lr=1e-3, batch=128,target="standard", seed=SEED, early_stopping=True, max_iter=500, nic=15):
    mlp = MLPRegressor(hidden_layer_sizes=hidden, activation=activation, alpha=alpha,learning_rate_init=lr, batch_size=batch, max_iter=max_iter,
                       early_stopping=early_stopping, validation_fraction=0.1, n_iter_no_change=nic,random_state=seed)
    if target == "raw":
        return TransformedTargetRegressor(regressor=mlp)
    if target == "standard":
        return TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
    if target == "log":
        tt = Pipeline([("log", FunctionTransformer(np.log1p, np.expm1, validate=False)),
                       ("std", StandardScaler())])
        return TransformedTargetRegressor(regressor=mlp, transformer=tt)
    raise ValueError(target)

class SeedEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, base=None, n_members=N_ENSEMBLE):
        self.base = base
        self.n_members = n_members

    def fit(self, X, y):
        self.models_ = [clone(self.base).set_params(regressor__random_state=SEED + i).fit(X, y)
                        for i in range(self.n_members)]
        return self
    
    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)

def cv_scores(model, X, y, cv):
    res = cross_validate(clone(model), X, y, cv=cv, n_jobs=-1,scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
    return {"cv_RMSE": -res["test_neg_root_mean_squared_error"].mean(),
            "cv_RMSE_std": res["test_neg_root_mean_squared_error"].std(),
            "cv_MAE": -res["test_neg_mean_absolute_error"].mean(),
            "cv_R2": res["test_r2"].mean()}

def partial_dependence(model, X, col, n=12):
    grid = np.unique(np.percentile(X[col], np.linspace(5, 95, n)))
    Xv = X.copy()
    curve = []
    for v in grid:
        Xv[col] = v
        curve.append(np.mean(model.predict(Xv)))
    return grid, np.array(curve)

def _mlp(p, target_mode):
    return make_model(p["hidden_layer_sizes"], p["activation"], p["alpha"], p["learning_rate_init"],
                      p["batch_size"], target=target_mode, nic=p["n_iter_no_change"])

def _describe(p):
    return (f"hidden={p['hidden_layer_sizes']}, {p['activation']}, alpha={p['alpha']:.3g}, "
            f"lr={p['learning_rate_init']:.3g}, batch={p['batch_size']}, patience={p['n_iter_no_change']}")

def compare_search_strategies(search, t_random, target_mode, X_train, y_train, X_test, y_test, cv):
    rows = []
    def add(name, p, n_eval, best_cv, seconds, model=None):
        m = model if model is not None else _mlp(p, target_mode).fit(X_train, y_train)
        sc = score_all(y_test, m.predict(X_test))
        rows.append({"strategy": name, "evaluations": n_eval, "best_cv_RMSE": best_cv,
                     "test_RMSE": sc["RMSE"], "test_MAE": sc["MAE"], "test_R2": sc["R2"],
                     "seconds": seconds, "best_settings": _describe(p)})
    strip = lambda d: {k.replace("regressor__", ""): v for k, v in d.items()}
    res = search.cv_results_
    add(f"Random search (used, {N_ITER_SEARCH} trials)", strip(search.best_params_), N_ITER_SEARCH,
        -search.best_score_, t_random, model=search.best_estimator_)
    i = int(np.argmax(res["mean_test_score"][:N_COMPARE]))
    add(f"Random search ({N_COMPARE} trials)", strip(res["params"][i]), N_COMPARE, -res["mean_test_score"][i],t_random * N_COMPARE / N_ITER_SEARCH)

    evaluate = lambda p: cv_scores(_mlp(p, target_mode), X_train, y_train, cv)["cv_RMSE"]
    t0 = time.perf_counter()
    grid = [{"hidden_layer_sizes": h, "activation": "relu", "alpha": al, "learning_rate_init": lr,"batch_size": 128, "n_iter_no_change": 15}
            for h in [(64,), (128,), (64, 32), (128, 64), (256, 128)] for al in (1e-4, 1e-2) for lr in (1e-3, 1e-2)]
    hist = [(p, evaluate(p)) for p in grid]
    p, sc = min(hist, key=lambda h: h[1])
    add("Grid search", p, len(hist), sc, time.perf_counter() - t0)

    # Bayesian optimisation over the same space as the random search: 8 random starts then guided trials
    t0 = time.perf_counter()
    space = {"hidden_layer_sizes": ("cat", [(32,), (64,), (128,), (256,), (64, 32), (128, 64), (256, 128),(128, 64, 32), (256, 128, 64)]),
             "activation": ("cat", ["relu", "tanh"]), "alpha": ("log", 1e-5, 1e1),
             "learning_rate_init": ("log", 1e-4, 3e-2), "batch_size": ("cat", [32, 64, 128, 256]),
             "n_iter_no_change": ("cat", [10, 15, 25])}
    hist = bayes_search(evaluate, space, n_total=N_COMPARE, n_init=8, seed=SEED)
    p, sc = min(hist, key=lambda h: h[1])
    add("Bayesian optimisation", p, len(hist), sc, time.perf_counter() - t0)

    out = pd.DataFrame(rows)
    out["best_cv_RMSE"] = out["best_cv_RMSE"].round(4)
    out[["test_RMSE", "test_MAE", "test_R2", "seconds"]] = out[["test_RMSE", "test_MAE", "test_R2", "seconds"]].round(4)
    return out

# MLP TRAINING, REFINEMENT AND EVALUATION
def train_mlp():
    np.random.seed(SEED)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Data
    print(LINE)
    print("1. Data")
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    date_test = meta_test[DATE_COL]
    cols = list(X_train.columns)
    print(f"Train : {len(X_train):,} rows | Test : {len(X_test):,} rows | Inputs : {X_train.shape[1]}")
    print(f"Test dates {date_test.min().date()} to {date_test.max().date()} (latest dates held out)")
    print(f"{TARGET}: train mean {y_train.mean():.1f}, max {y_train.max()}, skewness {stats.skew(y_train):.2f}")
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values reached the model - fix them in data_cleaning.py")
    print("Missing values : none (handled upstream in data_cleaning.py: median / mode imputation)")
    leak = leakage_check(X_train, y_train, X_test, meta_test)
    print(LINE + "\n")
    cv = TimeSeriesSplit(n_splits=N_SPLITS)

    # Reference point
    print(LINE)
    print("2. Reference point")
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    dummy_scores = score_all(y_test, dummy.predict(X_test))
    print(f"Mean-only dummy: MAE {dummy_scores['MAE']:.2f}, RMSE {dummy_scores['RMSE']:.2f}, R2 {dummy_scores['R2']:.3f}")
    print(LINE + "\n")

    # Refinement experiments
    print(LINE)
    print("3. Refinement experiments (cross-validation on TRAIN data only)")
    variants = {
        "V0 sklearn defaults (100,), raw target": make_model((100,), target="raw", early_stopping=False, max_iter=200),
        "V1 (64,32) + standardised target": make_model((64, 32), target="standard"),
        "V2 (64,32) + log + standardised target": make_model((64, 32), target="log"),
        "V3 (128,64) + standardised target": make_model((128, 64), target="standard"),
    }
    rows = [{"variant": n, **cv_scores(m, X_train, y_train, cv)} for n, m in variants.items()]
    exp = pd.DataFrame(rows).round(4)
    print(exp.to_string(index=False))
    exp.to_csv(REPORT_DIR / "experiments_cv.csv", index=False)
    target_mode = "log" if exp.loc[exp.variant.str.contains("log"), "cv_RMSE"].iloc[0] < \
        exp.loc[exp.variant.str.contains("V1"), "cv_RMSE"].iloc[0] else "standard"
    print(f"Target representation chosen by CV: {target_mode}")
    print(LINE + "\n")

    # Tuning
    print(LINE)
    print("4. Hyper-parameter tuning (RandomizedSearchCV, TimeSeriesSplit)")
    before_p = {"hidden_layer_sizes": (100,), "activation": "relu", "alpha": 1e-4, "learning_rate_init": 1e-3, "batch_size": 200, "n_iter_no_change": 15}
    mk_before = lambda: make_model((100,), "relu", 1e-4, 1e-3, 200, target=target_mode)
    before = mk_before().fit(X_train, y_train)
    before_cv = cv_scores(mk_before(), X_train, y_train, cv)
    space = {
        "regressor__hidden_layer_sizes": [(32,), (64,), (128,), (256,), (64, 32), (128, 64), (256, 128),(128, 64, 32), (256, 128, 64)],
        "regressor__activation": ["relu", "tanh"],
        "regressor__alpha": loguniform(1e-5, 1e1),
        "regressor__learning_rate_init": loguniform(1e-4, 3e-2),
        "regressor__batch_size": [32, 64, 128, 256],
        "regressor__n_iter_no_change": [10, 15, 25],
    }
    search = RandomizedSearchCV(make_model(target=target_mode), space, n_iter=N_ITER_SEARCH, cv=cv,scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=SEED, refit=True)
    t_random = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(X_train, y_train)
    t_random = time.perf_counter() - t_random
    conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    if conv:
        print(f"NOTE: {len(conv)} MLP candidate(s) hit ConvergenceWarning (max_iter reached) - early stopping keeps the best weights, but their CV scores are still ranked, not trusted blindly.")
    
    best_params = {k.replace("regressor__", ""): v for k, v in search.best_params_.items()}
    trials = pd.DataFrame(search.cv_results_)
    trials["cv_RMSE"] = -trials["mean_test_score"]
    trials = trials.rename(columns=lambda c: c.replace("param_regressor__", ""))
    trials = trials[list(best_params) + ["cv_RMSE", "std_test_score", "rank_test_score"]].sort_values("rank_test_score")
    trials.to_csv(REPORT_DIR / "tuning_trials.csv", index=False)
    hp = pd.DataFrame({"before_tuning": {k: str(v) for k, v in before_p.items()},"after_tuning": {k: (f"{v:.6g}" if isinstance(v, float) else str(v)) for k, v in best_params.items()}})
    hp.to_csv(REPORT_DIR / "hyperparameters_before_after.csv")

    print(f"Candidates tried : {N_ITER_SEARCH} (x {N_SPLITS} folds)")
    print("\nSettings BEFORE vs AFTER tuning:")
    print(hp.to_string())
    print(f"\nCV RMSE before tuning: {before_cv['cv_RMSE']:.3f} (+/- {before_cv['cv_RMSE_std']:.3f}) -> "
          f"after tuning: {-search.best_score_:.3f}")
    print("Top-5 CV RMSE    :", trials["cv_RMSE"].head(5).round(3).tolist())

    print("\nSearch-strategy comparison (same CV, same budget per strategy)(this takes a few minutes...)")
    strat = compare_search_strategies(search, t_random, target_mode, X_train, y_train, X_test, y_test, cv)
    strat.to_csv(REPORT_DIR / "search_strategy_comparison.csv", index=False)
    print(strat.drop(columns=["best_settings"]).to_string(index=False))
    win = strat.sort_values("best_cv_RMSE").iloc[0]
    print(f"\nBest by CV: {win['strategy']} (CV RMSE {win['best_cv_RMSE']:.4f}); random search used {-search.best_score_:.4f}.")
    print(LINE + "\n")

    # Seed-averaging
    print(LINE)
    print(f"5. Seed-averaging: {N_ENSEMBLE} identical MLPs with different random starts")
    best_single = search.best_estimator_
    ens = SeedEnsemble(base=clone(search.best_estimator_), n_members=N_ENSEMBLE).fit(X_train, y_train)
    single_pred = np.clip(best_single.predict(X_test), 0, None)
    ens_pred = np.clip(ens.predict(X_test), 0, None)
    member_rmse = [score_all(y_test, np.clip(m.predict(X_test), 0, None))["RMSE"] for m in ens.models_]
    print(f"RMSE of the {N_ENSEMBLE} individual networks: {np.round(member_rmse, 3).tolist()}")
    print(f"Spread across seeds (std): {np.std(member_rmse):.3f}  -> how much a single network depends on luck")
    print(f"Seed-averaged RMSE: {score_all(y_test, ens_pred)['RMSE']:.3f}")
    print(LINE + "\n")

    # Final evaluation
    print(LINE)
    print("6. Evaluation (test set = most recent dates)")
    before_pred = np.clip(before.predict(X_test), 0, None)
    results = {"dummy_mean": dummy_scores, "base": score_all(y_test, before_pred),"tuned_single": score_all(y_test, single_pred), "tuned": score_all(y_test, ens_pred)}
    cmp = pd.DataFrame(results).T.round(4)
    print(cmp.to_string())
    cmp.to_csv(REPORT_DIR / "test_metrics_comparison.csv")
    ba = pd.DataFrame({"before tuning": results["base"], "after tuning (single)": results["tuned_single"],
                       "after tuning (seed-averaged)": results["tuned"]}).T[["MAE", "RMSE", "R2"]].round(4)
    ba.to_csv(REPORT_DIR / "before_vs_after_tuning.csv")

    b, a = results["base"], results["tuned"]
    print("\nBEFORE vs AFTER tuning (test set):")
    print(ba.to_string())
    print(f"RMSE {b['RMSE']:.3f} -> {a['RMSE']:.3f} ({100 * (b['RMSE'] - a['RMSE']) / b['RMSE']:.1f}% lower) | "
          f"MAE {b['MAE']:.3f} -> {a['MAE']:.3f} ({100 * (b['MAE'] - a['MAE']) / b['MAE']:.1f}% lower) | "
          f"R2 {b['R2']:.3f} -> {a['R2']:.3f}")
    final_pred, final_name = ens_pred, "tuned"
    yt = y_test.to_numpy(float)
    f = results[final_name]
    print(f"\nFinal model ({final_name}): off by {f['MAE']:.1f} units on average (mean sales {yt.mean():.1f}), R2 {f['R2']:.3f}")

    # Bootstrap
    rng = np.random.default_rng(SEED)
    boot_rmse, boot_diff = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(yt), len(yt))
        r_m = np.sqrt(np.mean((yt[idx] - final_pred[idx]) ** 2))
        r_l = np.sqrt(np.mean((yt[idx] - before_pred[idx]) ** 2))
        boot_rmse.append(r_m)
        boot_diff.append(r_l - r_m)
    lo, hi = np.percentile(boot_rmse, [2.5, 97.5])
    dlo, dhi = np.percentile(boot_diff, [2.5, 97.5])
    print(f"Bootstrap 95% CI for MLP RMSE: [{lo:.3f}, {hi:.3f}]")
    print(f"Paired bootstrap, RMSE(before) - RMSE(after): mean {np.mean(boot_diff):+.3f}, 95% CI [{dlo:.3f}, {dhi:.3f}]")
    verdict = ("tuning gives a significant improvement" if dlo > 0 else
               "tuning made the MLP significantly WORSE" if dhi < 0 else
               "the tuning gain is NOT statistically significant")
    print(f"-> {verdict} (interval {'excludes' if dlo > 0 or dhi < 0 else 'includes'} 0).")
    print(LINE + "\n")

    # Generalisation
    print(LINE)
    print("7. Generalisation")
    train_pred = np.clip(ens.predict(X_train), 0, None)
    tr = score_all(y_train, train_pred)
    print(f"Train RMSE {tr['RMSE']:.3f} vs test RMSE {f['RMSE']:.3f} (gap {f['RMSE'] - tr['RMSE']:+.3f}); train R2 {tr['R2']:.3f} vs test R2 {f['R2']:.3f}")
    print("A large gap means over-fitting; a small gap with a low R2 means the limit is the data, not the model.\n")
    lc = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        n = int(len(X_train) * frac)
        m = clone(best_single).fit(X_train.iloc[:n], y_train.iloc[:n])
        lc.append({"train_fraction": frac, "train_rows": n,
                   "train_RMSE": score_all(y_train.iloc[:n], np.clip(m.predict(X_train.iloc[:n]), 0, None))["RMSE"],
                   "test_RMSE": score_all(y_test, np.clip(m.predict(X_test), 0, None))["RMSE"]})
    lc = pd.DataFrame(lc).round(3)
    lc.to_csv(REPORT_DIR / "learning_curve.csv", index=False)
    print(lc.to_string(index=False))
    print("If test RMSE is still falling at 100%, more data would help; if it is flat, the model has saturated.")
    print(LINE + "\n")

    # Interpretability
    print(LINE)
    print("8. Key drivers of sales")
    perm = permutation_importance(ens, X_test, y_test, scoring="neg_root_mean_squared_error",n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=cols).sort_values(ascending=False)
    imp.to_csv(REPORT_DIR / "permutation_importance.csv", header=["rmse_increase"])
    print("Permutation importance (RMSE increase when the input is shuffled):")
    print(imp.head(8).round(3).to_string())
    pdps = {}
    for col in [c for c in PDP_FEATURES if c in cols]:
        pdps[col] = partial_dependence(ens, X_test, col)
    print("\nPartial-dependence curves saved: they show the SHAPE of each effect (straight = linear, bend = non-linear).")
    print(LINE + "\n")

    # Error analysis
    print(LINE)
    print("9. Error analysis")
    resid = yt - final_pred
    print(f"Mean residual (bias): {-resid.mean():+.2f} units  (0 = no systematic over/under-forecast)")
    r_ph, p_ph = stats.spearmanr(final_pred, np.abs(resid))
    print(f"Error grows with predicted size? Spearman(|residual|, prediction) = {r_ph:.2f} (p={p_ph:.1e})")
    print(f"Residual skewness {stats.skew(resid):.2f}, excess kurtosis {stats.kurtosis(resid):.2f}")
    print(f"Over-forecast: {np.mean(resid < 0):.1%} of rows | under-forecast: {np.mean(resid > 0):.1%}")
    big = np.abs(resid) > 2 * f["MAE"]
    print(f"Large misses (> 2 x MAE = {2 * f['MAE']:.1f} units): {big.mean():.1%} of rows; "
          f"their average actual sales {yt[big].mean():.1f} vs {yt[~big].mean():.1f} for the rest")

    slices = []
    for prefix in GROUP_PREFIXES:
        label = decode_group(X_test, prefix)
        for val in sorted(label.unique()):
            m = (label == val).to_numpy()
            if m.sum() >= 30:
                s = score_all(yt[m], final_pred[m])
                slices.append({"slice": prefix.rstrip("_"), "value": val, "rows": int(m.sum()),"MAE": s["MAE"], "RMSE": s["RMSE"], "R2": s["R2"], "Bias": s["Bias"]})
    dts = pd.to_datetime(date_test).reset_index(drop=True)
    for i, chunk in enumerate(np.array_split(np.arange(len(dts)), 3), 1):
        s = score_all(yt[chunk], final_pred[chunk])
        slices.append({"slice": "Time period", "value": f"T{i}: {dts[chunk[0]].date()} to {dts[chunk[-1]].date()}","rows": len(chunk), "MAE": s["MAE"], "RMSE": s["RMSE"], "R2": s["R2"], "Bias": s["Bias"]})
    rob = pd.DataFrame(slices).round(3)
    rob.to_csv(REPORT_DIR / "robustness_by_slice.csv", index=False)
    print("\nRobustness by slice (large gaps = weak spots):")
    print(rob.to_string(index=False))

    worst = pd.DataFrame({"Date": date_test.values, "Actual": yt, "Predicted": final_pred.round(1),"AbsError": np.abs(resid).round(1)}).sort_values("AbsError", ascending=False)
    worst.head(20).to_csv(REPORT_DIR / "worst_predictions.csv", index=False)

    pd.DataFrame({"Date": date_test.values, "Transaction_ID": meta_test["Transaction_ID"].values,
                  "Store_ID": meta_test["Store_ID"].values, "Product_ID": meta_test["Product_ID"].values,
                  "Actual_Units": yt, "Predicted_Units": final_pred.round(2),
                  "Error": (final_pred - yt).round(2),
                  "Predicted_Units_Before_Tuning": before_pred.round(2)}).to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    print(LINE + "\n")

    # Plots
    print(LINE)
    print("10. Plots")
    _save_plots(ens, yt, final_pred, resid, imp, results, pdps, lc, trials, before_cv)
    print(f"Saved to {REPORT_DIR}")
    print(LINE + "\n")

    # Summary + save
    print(LINE)
    print("11. Summary and saving")
    print(f"Before tuning : RMSE {b['RMSE']:.3f} | MAE {b['MAE']:.3f} | R2 {b['R2']:.3f}")
    print(f"After tuning  : RMSE {a['RMSE']:.3f} | MAE {a['MAE']:.3f} | R2 {a['R2']:.3f}  (RMSE change {a['RMSE'] - b['RMSE']:+.3f})")
    if dlo <= 0:
        print("Tuning gave no statistically significant gain: the limit is the data, not the settings - a valid finding.")
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": ens.models_, "features": cols, "best_params": best_params,
                 "target_mode": target_mode, "metrics": results}, MODEL_FILE)
    write_metrics_json(REPORT_DIR / "metrics.json", model="mlp", n_train=len(X_train), n_test=len(X_test),
                       n_features=X_train.shape[1], test_dates=date_test,
                       base_params={k: str(v) for k, v in before_p.items()},
                       tuned_params={k: str(v) for k, v in best_params.items()},
                       search_desc=f"RandomizedSearchCV ({N_ITER_SEARCH} candidates, TimeSeriesSplit, {N_ENSEMBLE}-member seed-averaging)",
                       cv_rmse_base=before_cv["cv_RMSE"], cv_rmse_tuned=-search.best_score_, test_metrics=results,
                       boot_ci=(lo, hi), paired_ci=(dlo, dhi), strategies=strat.to_dict("records"),
                       families=[], leakage=leak, model_file=MODEL_FILE, output_dir=REPORT_DIR)
    print(f"Model saved   : {MODEL_FILE}")
    print(f"Reports saved : {REPORT_DIR}")
    print(LINE + "\n")
    return ens

def predict_units(bundle, X):
    return np.clip(np.mean([m.predict(X[bundle["features"]]) for m in bundle["models"]], axis=0), 0, None)

# PLOTS
def _save_plots(ens, y, pred, resid, imp, results, pdps, lc, trials, before_cv):
    reg = ens.models_[0].regressor_
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(reg.loss_curve_); axs[0].set(title="Training loss", xlabel="epoch", ylabel="loss")
    axs[1].plot(reg.validation_scores_); axs[1].set(title="Validation R2 (early stopping)", xlabel="epoch", ylabel="R2")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "training_curves.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, pred, s=5, alpha=0.3)
    lim = [0, max(y.max(), pred.max())]
    ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
    ax.set(xlabel="Actual units sold", ylabel="Predicted units sold", title="MLP: actual vs predicted (test set)")
    ax.legend(); fig.tight_layout(); fig.savefig(REPORT_DIR / "actual_vs_predicted.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(pred, resid, s=5, alpha=0.3); ax.axhline(0, color="r", lw=1)
    ax.set(xlabel="Predicted units", ylabel="Residual (actual - predicted)", title="Residuals vs predicted")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "residuals_vs_predicted.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    axs[0].hist(resid, bins=50, color="#2a7ab0"); axs[0].set(title="Residual distribution", xlabel="Residual (units)")
    stats.probplot(resid, dist="norm", plot=axs[1]); axs[1].set_title("Q-Q plot of residuals")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "residual_distribution.png", dpi=150); plt.close(fig)

    t = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(t.index, t.values, color="#2a7ab0")
    ax.set(title="MLP permutation importance", xlabel="RMSE increase when shuffled")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "permutation_importance.png", dpi=150); plt.close(fig)

    if pdps:
        fig, axs = plt.subplots(1, len(pdps), figsize=(4 * len(pdps), 3.6), squeeze=False)
        for ax, (col, (g, c_mlp)) in zip(axs[0], pdps.items()):
            ax.plot(g, c_mlp, "o-")
            ax.set(title=col, xlabel="scaled value", ylabel="avg predicted units")
        fig.suptitle("Partial dependence: shape of each effect", y=1.03)
        fig.tight_layout(); fig.savefig(REPORT_DIR / "partial_dependence.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(lc.train_rows, lc.train_RMSE, "o-", label="train"); ax.plot(lc.train_rows, lc.test_RMSE, "s-", label="test")
    ax.set(xlabel="training rows (earliest dates)", ylabel="RMSE", title="Learning curve"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORT_DIR / "learning_curve.png", dpi=150); plt.close(fig)

    m = pd.DataFrame({k: results[k] for k in ("base", "tuned_single", "tuned")}).T[["MAE", "RMSE"]] \
        .rename(index={"base": "before tuning", "tuned_single": "after tuning (single)", "tuned": "after tuning (seed-averaged)"})
    ax = m.plot.bar(figsize=(7, 4), rot=0)
    ax.set_title("MLP before vs after tuning (test set, lower = better)")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout(); plt.savefig(REPORT_DIR / "tuning_before_after.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(range(1, len(trials) + 1), trials["cv_RMSE"].values, s=25, label="tuning trials (ranked)")
    ax.axhline(before_cv["cv_RMSE"], color="r", ls="--", label="before tuning (defaults)")
    ax.axhline(trials["cv_RMSE"].min(), color="g", ls="--", label="best after tuning")
    ax.set(xlabel="trial rank (1 = best)", ylabel="CV RMSE", title="Tuning trials vs default settings"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORT_DIR / "tuning_trials.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    train_mlp()