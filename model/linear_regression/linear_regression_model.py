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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error, median_absolute_error,r2_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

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

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_DIR = Path(__file__).resolve().parent
MODEL_FILE = MODEL_DIR / "linear_regression_model.joblib"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
N_ITER_SEARCH = 40
SOLVER_ITER, SOLVER_TOL = 20000, 1e-3
N_BOOTSTRAP = 500
N_BOOT_COEF = 200
ALPHA_RANGE = {"Ridge": (1e-2, 1e3), "Lasso": (1e-3, 1.0), "ElasticNet": (1e-3, 1.0)}
GROUP_PREFIXES = ["Product_Category_", "Store_Type_", "Weather_Condition_"]
INTERACTION_COLS = ["Unit_Price", "Discount_Percent", "Marketing_Spend","Customer_Footfall", "Month", "Promotion", "Holiday"]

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

def write_metrics_json(path, *, model, n_train, n_test, n_features, test_dates, base_params, tuned_params,search_desc, cv_rmse_base, cv_rmse_tuned, test_metrics, boot_ci, paired_ci,strategies, families, leakage, model_file, output_dir, missing_data=None, shortlist=None):
    doc = {
        "schema_version": 1, "model": model, "task": "regression", "target": TARGET, "seed": SEED,
        "data": {"n_train": int(n_train), "n_test": int(n_test), "n_features": int(n_features),
                 "test_start": str(pd.to_datetime(test_dates).min().date()),
                 "test_end": str(pd.to_datetime(test_dates).max().date())},
        "base": {"description": "untuned reference model", "params": base_params},
        "tuned": {"description": "final model after tuning", "search": search_desc, "params": tuned_params},
        "cv": {"scheme": "TimeSeriesSplit", "folds": N_SPLITS, "rmse_base": float(cv_rmse_base),
               "rmse_tuned": float(cv_rmse_tuned)},
        "test_metrics": test_metrics,
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "tuned_rmse_ci95": [float(boot_ci[0]), float(boot_ci[1])],
                      "paired_base_minus_tuned_ci95": [float(paired_ci[0]), float(paired_ci[1])],
                      "tuning_gain_significant": bool(paired_ci[0] > 0)},
        "search_strategies": strategies, "family_comparison": families, "leakage_checks": leakage,
        "missing_data_strategies": missing_data, "shortlist": shortlist,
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

def make_pipeline(feature_cols, reg, use_interactions=False, use_l1_selection=False, log_target=False):
    steps = []
    if use_interactions:
        cols = [c for c in INTERACTION_COLS if c in feature_cols]
        steps.append(("interact", ColumnTransformer(
            [("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False), cols)],
            remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")))
    if use_l1_selection:
        steps.append(("select", SelectFromModel(
            Lasso(alpha=0.01, max_iter=SOLVER_ITER, tol=SOLVER_TOL, random_state=SEED), threshold=1e-6)))
    steps.append(("reg", reg))
    pipe = Pipeline(steps)
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe

def inner(model):
    return model.regressor_ if isinstance(model, TransformedTargetRegressor) else model

def feature_names_of(pipe, input_cols):
    names = np.array(input_cols)
    if not isinstance(pipe.named_steps.get("interact", "passthrough"), str):
        names = np.array(pipe.named_steps["interact"].get_feature_names_out())
    if not isinstance(pipe.named_steps.get("select", "passthrough"), str):
        names = names[pipe.named_steps["select"].get_support()]
    return names

def cv_rmse_mae(model, X, y, cv):
    res = cross_validate(clone(model), X, y, cv=cv, n_jobs=-1,scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
    return {"cv_RMSE": -res["test_neg_root_mean_squared_error"].mean(),
            "cv_RMSE_std": res["test_neg_root_mean_squared_error"].std(),
            "cv_MAE": -res["test_neg_mean_absolute_error"].mean(),
            "cv_R2": res["test_r2"].mean()}

def trials_table(search, log_target):
    r = pd.DataFrame(search.cv_results_)
    pre = "param_regressor__" if log_target else "param_"
    on = lambda c: r[pre + c].map(lambda v: "no" if isinstance(v, str) else "yes")
    return pd.DataFrame({"target": "log1p(units)" if log_target else "units", "model": r[pre + "reg"].map(lambda m: type(m).__name__),
                         "interactions": on("interact"), "l1_selection": on("select"),"alpha": r[pre + "reg__alpha"].astype(float).round(5),
                         "cv_RMSE": -r["mean_test_score"]})

def _candidate(cols, p):
    if p["family"] == "Ridge":
        reg = Ridge(alpha=p["alpha"])
    elif p["family"] == "Lasso":
        reg = Lasso(alpha=p["alpha"], max_iter=SOLVER_ITER, tol=SOLVER_TOL)
    else:
        reg = ElasticNet(alpha=p["alpha"], l1_ratio=p["l1"], max_iter=SOLVER_ITER, tol=SOLVER_TOL)
    return make_pipeline(cols, reg, use_interactions=p["interact"], use_l1_selection=p["select"],log_target=p["log"])

def _describe(p):
    return (f"{p['family']} alpha={p['alpha']:.4g}" +
            (f" l1_ratio={p['l1']}" if p["family"] == "ElasticNet" else "") +
            f", interactions={'yes' if p['interact'] else 'no'}, l1_selection={'yes' if p['select'] else 'no'}"
            f", target={'log1p(units)' if p['log'] else 'units'}")

def compare_search_strategies(cols, X_train, y_train, X_test, y_test, cv, random_row):
    rows = [random_row]
    def evaluate(p):
        return cv_rmse_mae(_candidate(cols, p), X_train, y_train, cv)["cv_RMSE"]

    def finish(name, hist, seconds):
        p, best = min(hist, key=lambda h: h[1])
        m = _candidate(cols, p).fit(X_train, y_train)
        sc = score_all(y_test, m.predict(X_test))
        rows.append({"strategy": name, "evaluations": len(hist), "best_cv_RMSE": best,
                     "test_RMSE": sc["RMSE"], "test_MAE": sc["MAE"], "test_R2": sc["R2"],
                     "seconds": seconds, "best_settings": _describe(p)})
    t0 = time.perf_counter()
    structures = [{"interact": i, "select": sl, "log": lg} for i in (False, True) for sl in (False, True)
                  for lg in (False, True)]
    settings = [{"family": "Ridge", "alpha": 1.0, "l1": 0.5}, {"family": "Ridge", "alpha": 100.0, "l1": 0.5},
                {"family": "Lasso", "alpha": 0.01, "l1": 0.5}, {"family": "Lasso", "alpha": 0.1, "l1": 0.5},
                {"family": "ElasticNet", "alpha": 0.03, "l1": 0.5}]
    hist = [(p, evaluate(p)) for p in ({**st, **se} for st in structures for se in settings)]
    finish("Grid search", hist, time.perf_counter() - t0)
    t0 = time.perf_counter()

    def to_p(u):
        lo, hi = ALPHA_RANGE[u["family"]]
        return {**u, "alpha": float(np.exp(np.log(lo) + u["a"] * (np.log(hi) - np.log(lo))))}

    space = {"family": ("cat", ["Ridge", "Lasso", "ElasticNet"]), "a": ("unit",),
             "l1": ("cat", [0.2, 0.5, 0.8]),
             "interact": ("cat", [False, True]), "select": ("cat", [False, True]),
             "log": ("cat", [False, True])}
    raw = bayes_search(lambda u: evaluate(to_p(u)), space, n_total=N_ITER_SEARCH, n_init=10, seed=SEED)
    finish("Bayesian optimisation", [(to_p(u), sc) for u, sc in raw], time.perf_counter() - t0)
    out = pd.DataFrame(rows)
    out["best_cv_RMSE"] = out["best_cv_RMSE"].round(4)
    return out

# MISSING-DATA STRATEGY EXPERIMENT 
def missing_data_strategy_experiment(cols, X_train, y_train, cv):
    print(LINE)
    print("2b. Missing-data strategy comparison (only on TRAIN data)")
    rng = np.random.default_rng(SEED)
    Xn = X_train.copy()
    yv = y_train.copy()
    nan_frac = float(Xn.isna().to_numpy().mean())
    if nan_frac == 0.0:
        inject_cols = [c for c in ["Marketing_Spend", "Customer_Footfall", "Inventory_Level"] if c in Xn.columns][:3]
        if inject_cols:
            mask = rng.random((len(Xn), len(inject_cols))) < 0.02
            for j, c in enumerate(inject_cols):
                Xn.loc[mask[:, j], c] = np.nan
        print(f"No NaNs in the loaded data -> injected a 2% missing pattern on {inject_cols} for the comparison.")
    strategies = {
        "A complete-case (dropna)": "dropna",
        "B median / mode impute": SimpleImputer(strategy="median"),
        "C iterative (MICE-style)": IterativeImputer(random_state=SEED, max_iter=10, sample_posterior=False),
    }
    rows = []
    for name, strat in strategies.items():
        if strat == "dropna":
            keep = ~(Xn.isna().any(axis=1))
            Xs, ys = Xn.loc[keep], yv.loc[keep]
            if len(Xs) < 100:
                rows.append({"strategy": name, "train_rows": int(len(Xs)), "cv_RMSE": float("nan"),"cv_MAE": float("nan"), "cv_R2": float("nan")})
                continue
            cv_s = list(TimeSeriesSplit(n_splits=N_SPLITS).split(Xs))
            res = cross_validate(make_pipeline(cols, LinearRegression()), Xs, ys, cv=cv_s, n_jobs=-1,scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
        else:
            imp_pipe = Pipeline([("imp", strat), ("reg", LinearRegression())])
            res = cross_validate(imp_pipe, Xn, yv, cv=cv, n_jobs=-1,scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
        rows.append({"strategy": name, "train_rows": int(len(Xn) if strat != "dropna" else (Xn.notna().all(axis=1)).sum()),
                     "cv_RMSE": float(-res["test_neg_root_mean_squared_error"].mean()),
                     "cv_MAE": float(-res["test_neg_mean_absolute_error"].mean()),
                     "cv_R2": float(res["test_r2"].mean())})
    md = pd.DataFrame(rows).round(4)
    md.to_csv(OUTPUT_DIR / "missing_data_strategy.csv", index=False)
    print(md.to_string(index=False))
    best_row = md.sort_values("cv_RMSE").iloc[0]
    print(f"Best by CV: {best_row['strategy']} (CV RMSE {best_row['cv_RMSE']:.4f}). ")
    print(LINE + "\n")
    return md.to_dict("records")

# BASE MODEL -> TUNED MODEL -> EVALUATION
def train_linear_regression():
    np.random.seed(SEED)
    print(LINE)
    print("1. Data")
    X_train, y_train, X_test, y_test, meta_test = load_model_data()
    date_test = meta_test[DATE_COL]
    cols = list(X_train.columns)
    print(f"Train : {len(X_train):,} rows | Test : {len(X_test):,} rows | Inputs : {X_train.shape[1]}")
    print(f"Test dates {date_test.min().date()} to {date_test.max().date()} (latest dates held out)")
    print(f"{TARGET}: train mean {y_train.mean():.1f}, median {y_train.median():.0f}, "
          f"min {y_train.min()}, max {y_train.max()} | skewness {stats.skew(y_train):.2f}")
    print("Skewness > 0.5 means a long right tail -> a log-transformed target is worth testing (V1).")
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values reached the model - fix them in data_cleaning.py")
    print("Missing values : none (handled upstream in data_cleaning.py: median / mode imputation)")
    leak = leakage_check(X_train, y_train, X_test, meta_test)
    print(LINE + "\n")

    cv = TimeSeriesSplit(n_splits=N_SPLITS)

    # 2. Reference point
    print(LINE)
    print("2. Reference point (is the baseline learning anything?)")
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    dummy_scores = score_all(y_test, dummy.predict(X_test))
    print(f"Always predict the training mean ({y_train.mean():.1f} units): "
          f"MAE {dummy_scores['MAE']:.2f}, RMSE {dummy_scores['RMSE']:.2f}, R2 {dummy_scores['R2']:.3f}")
    print(LINE + "\n")

    # Missing-data strategy comparison
    missing_md = missing_data_strategy_experiment(cols, X_train, y_train, cv)

    # 3. BASE model
    print(LINE)
    print("3. BASE model (plain Linear Regression / OLS, no tuning)")
    base = make_pipeline(cols, LinearRegression()).fit(X_train, y_train)
    base_cv = cv_rmse_mae(base, X_train, y_train, cv)
    print(f"Time-series CV ({N_SPLITS} folds): RMSE {base_cv['cv_RMSE']:.2f} +/- {base_cv['cv_RMSE_std']:.2f} | "
          f"MAE {base_cv['cv_MAE']:.2f} | R2 {base_cv['cv_R2']:.3f}")
    print("A small +/- means the score is stable from fold to fold.")
    print(LINE + "\n")

    # 4. Refinement experiments
    print(LINE)
    print("4. Refinement experiments (cross-validation on TRAIN data only)")
    variants = {
        "V0 OLS baseline": base,
        "V1 + log target": make_pipeline(cols, LinearRegression(), log_target=True),
        "V2 + interactions": make_pipeline(cols, LinearRegression(), use_interactions=True),
        "V3 + log + interactions": make_pipeline(cols, LinearRegression(), use_interactions=True, log_target=True),
        "V4 Ridge (a=10)": make_pipeline(cols, Ridge(alpha=10), use_interactions=True, log_target=True),
    }
    exp = pd.DataFrame([{"variant": n, **cv_rmse_mae(m, X_train, y_train, cv)}
                        for n, m in variants.items()]).round(4)
    print(exp.to_string(index=False))
    exp.to_csv(OUTPUT_DIR / "experiments_cv.csv", index=False)
    print(LINE + "\n")

    # 5. TUNED model
    print(LINE)
    print("5. Hyper-parameter tuning (RandomizedSearchCV, TimeSeriesSplit)")
    best_cv, best_search, best_log, all_trials = np.inf, None, None, []
    fam_best = {}
    t_random = time.perf_counter()
    for log_target in (False, True):
        pipe = Pipeline([("interact", "passthrough"), ("select", "passthrough"), ("reg", Ridge())])
        inter = ColumnTransformer(
            [("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
              [c for c in INTERACTION_COLS if c in cols])],
            remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
        select = SelectFromModel(Lasso(alpha=0.01, max_iter=SOLVER_ITER, tol=SOLVER_TOL, random_state=SEED),threshold=1e-6)
        common = {"interact": ["passthrough", inter], "select": ["passthrough", select]}
        space = [
            {**common, "reg": [Ridge()], "reg__alpha": loguniform(1e-2, 1e3)},
            {**common, "reg": [Lasso(max_iter=SOLVER_ITER, tol=SOLVER_TOL)], "reg__alpha": loguniform(1e-3, 1)},
            {**common, "reg": [ElasticNet(max_iter=SOLVER_ITER, tol=SOLVER_TOL)],
             "reg__alpha": loguniform(1e-3, 1), "reg__l1_ratio": [0.2, 0.5, 0.8]},
        ]
        est = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1) if log_target else pipe
        if log_target:
            space = [{f"regressor__{k}": v for k, v in d.items()} for d in space]
        s = RandomizedSearchCV(est, space, n_iter=N_ITER_SEARCH // 2, cv=cv, n_jobs=-1, random_state=SEED,scoring="neg_root_mean_squared_error", refit=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            s.fit(X_train, y_train)
        conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        if conv:
            print(f"  NOTE: {len(conv)} Lasso/ElasticNet candidate(s) hit ConvergenceWarning - "
                  f"their coefficients are unreliable and they are still ranked by CV, not trusted blindly.")
        all_trials.append(trials_table(s, log_target))
        for params, sc in zip(s.cv_results_["params"], -s.cv_results_["mean_test_score"]):
            fam = type(params["regressor__reg" if log_target else "reg"]).__name__
            if fam not in fam_best or sc < fam_best[fam][0]:
                fam_best[fam] = (sc, est, params)
        print(f"  target = {'log1p(units)' if log_target else 'units       '} -> best CV RMSE {-s.best_score_:.3f}")
        if -s.best_score_ < best_cv:
            best_cv, best_search, best_log = -s.best_score_, s, log_target
    t_random = time.perf_counter() - t_random
    tuned = best_search.best_estimator_
    trials = pd.concat(all_trials).sort_values("cv_RMSE").reset_index(drop=True)
    trials.to_csv(OUTPUT_DIR / "tuning_trials.csv", index=False)

    # Settings BEFORE vs AFTER tuning
    reg = inner(tuned).named_steps["reg"]
    sel = not isinstance(inner(tuned).named_steps["select"], str)
    inter_on = not isinstance(inner(tuned).named_steps["interact"], str)
    hp = pd.DataFrame({
        "before_tuning": {"model": "LinearRegression (OLS)", "alpha": "none", "l1_ratio": "-","interactions": "no", "l1_selection": "no", "target": "units"},
        "after_tuning": {"model": type(reg).__name__, "alpha": f"{reg.alpha:.5g}",
                         "l1_ratio": str(getattr(reg, "l1_ratio", "-")),
                         "interactions": "yes" if inter_on else "no", "l1_selection": "yes" if sel else "no",
                         "target": "log1p(units)" if best_log else "units"}})
    hp.to_csv(OUTPUT_DIR / "hyperparameters_before_after.csv")
    print(f"Candidates tried : {N_ITER_SEARCH} (x {N_SPLITS} folds)")
    print("\nSettings BEFORE vs AFTER tuning:")
    print(hp.to_string())
    print(f"\nCV RMSE before tuning: {base_cv['cv_RMSE']:.3f} -> after tuning: {best_cv:.3f}")
    print(LINE + "\n")

    # 6. Final evaluation on the held-out LATEST dates
    print(LINE)
    print("6. Evaluation (test set = most recent dates)")
    pred_base = np.clip(base.predict(X_test), 0, None)
    pred = np.clip(tuned.predict(X_test), 0, None)
    results = {"dummy_mean": dummy_scores, "base": score_all(y_test, pred_base),"tuned": score_all(y_test, pred)}
    cmp = pd.DataFrame(results).T.round(4)
    print(cmp.to_string())
    cmp.to_csv(OUTPUT_DIR / "test_metrics_comparison.csv")
    pd.DataFrame({"before tuning": results["base"], "after tuning": results["tuned"]}).T[["MAE", "RMSE", "R2"]] \
        .round(4).to_csv(OUTPUT_DIR / "before_vs_after_tuning.csv")
    b, a = results["base"], results["tuned"]
    print(f"\nBEFORE vs AFTER tuning: RMSE {b['RMSE']:.3f} -> {a['RMSE']:.3f} "
          f"({100 * (b['RMSE'] - a['RMSE']) / b['RMSE']:.1f}% lower) | MAE {b['MAE']:.3f} -> {a['MAE']:.3f} "
          f"({100 * (b['MAE'] - a['MAE']) / b['MAE']:.1f}% lower) | R2 {b['R2']:.3f} -> {a['R2']:.3f}")
    print(f"On average the tuned model is off by {a['MAE']:.1f} units "
          f"(mean sales {y_test.mean():.1f}) and explains {a['R2']:.1%} of the variance.")

    # Bootstrap
    rng = np.random.default_rng(SEED)
    yt = y_test.to_numpy(float)
    boot, boot_diff = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(yt), len(yt))
        r_t = np.sqrt(np.mean((yt[idx] - pred[idx]) ** 2))
        boot.append(r_t)
        boot_diff.append(np.sqrt(np.mean((yt[idx] - pred_base[idx]) ** 2)) - r_t)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    dlo, dhi = np.percentile(boot_diff, [2.5, 97.5])
    print(f"Bootstrap 95% CI for tuned RMSE ({N_BOOTSTRAP} resamples): [{lo:.3f}, {hi:.3f}]")
    print(f"Paired bootstrap, RMSE(base) - RMSE(tuned): mean {np.mean(boot_diff):+.3f}, 95% CI [{dlo:.3f}, {dhi:.3f}] "
          f"-> tuning gain is {'significant' if dlo > 0 else 'NOT statistically significant'}")
    print(LINE + "\n")

    # Family + search-strategy comparison (chosen by CV)
    print(LINE)
    print("6b. Family comparison (Ridge vs Lasso vs ElasticNet) and search-strategy comparison")
    fam_rows = [{"family": "OLS (base)", "best_cv_RMSE": base_cv["cv_RMSE"], "test_MAE": b["MAE"],
                 "test_RMSE": b["RMSE"], "test_R2": b["R2"], "alpha": "none", "l1_ratio": "-",
                 "interactions": "no", "l1_selection": "no", "target": "units", "nonzero_coefs": len(cols)}]
    for fam in ("Ridge", "Lasso", "ElasticNet"):
        cv_f, est_f, params_f = fam_best[fam]
        m_f = clone(est_f).set_params(**clone(params_f, safe=False)).fit(X_train, y_train)
        sc_f = score_all(y_test, m_f.predict(X_test))
        in_f, reg_f = inner(m_f), inner(m_f).named_steps["reg"]
        fam_rows.append({"family": fam, "best_cv_RMSE": cv_f, "test_MAE": sc_f["MAE"], "test_RMSE": sc_f["RMSE"],
                         "test_R2": sc_f["R2"], "alpha": f"{reg_f.alpha:.5g}",
                         "l1_ratio": str(getattr(reg_f, "l1_ratio", "-")),
                         "interactions": "no" if isinstance(in_f.named_steps["interact"], str) else "yes",
                         "l1_selection": "no" if isinstance(in_f.named_steps["select"], str) else "yes",
                         "target": "log1p(units)" if isinstance(m_f, TransformedTargetRegressor) else "units",
                         "nonzero_coefs": int(np.sum(np.abs(reg_f.coef_) > 1e-8))})
    fam_df = pd.DataFrame(fam_rows)
    fam_df["best_cv_RMSE"] = fam_df["best_cv_RMSE"].round(4)
    fam_df[["test_MAE", "test_RMSE", "test_R2"]] = fam_df[["test_MAE", "test_RMSE", "test_R2"]].round(4)
    best_fam = fam_df.loc[fam_df["family"] != "OLS (base)"].sort_values("best_cv_RMSE").iloc[0]["family"]
    fam_df["chosen_by_cv"] = fam_df["family"] == best_fam
    fam_df.to_csv(OUTPUT_DIR / "family_comparison.csv", index=False)
    print("Family comparison (best CV candidate of each family; chosen by CV, test shown for reporting only):")
    print("The chosen_by_cv` column is the only selection criterion; test columns are shown after selection and were not used to choose.\n")
    print(fam_df.drop(columns=["target"]).to_string(index=False))
    print("\nLasso / ElasticNet set coefficients to exactly 0 (see nonzero_coefs); Ridge only shrinks them.")

    random_row = {"strategy": "Random search (used)", "evaluations": N_ITER_SEARCH, "best_cv_RMSE": best_cv,"test_RMSE": a["RMSE"], "test_MAE": a["MAE"], "test_R2": a["R2"], "seconds": t_random,
                  "best_settings": _describe({"family": type(reg).__name__, "alpha": reg.alpha,"l1": getattr(reg, "l1_ratio", "-"), "interact": inter_on,"select": sel, "log": best_log})}
    
    strat = compare_search_strategies(cols, X_train, y_train, X_test, y_test, cv, random_row)
    strat[["test_RMSE", "test_MAE", "test_R2", "seconds"]] = strat[["test_RMSE", "test_MAE", "test_R2", "seconds"]].round(4)
    strat.to_csv(OUTPUT_DIR / "search_strategy_comparison.csv", index=False)
    print("\nSearch strategies, same budget (%d CV evaluations each), judged by CV RMSE on TRAIN:" % N_ITER_SEARCH)
    print(strat.drop(columns=["best_settings"]).to_string(index=False))
    win = strat.sort_values("best_cv_RMSE").iloc[0]
    print(f"\nBest by CV: {win['strategy']} (CV RMSE {win['best_cv_RMSE']:.4f}); random search used {random_row['best_cv_RMSE']:.4f}. ")
    print(LINE + "\n")

    # LR-scoped shortlist: within-family + within-search-strategy candidates only.
    sl = pd.concat([
        fam_df.assign(scope="LR (within-family)", source="family_comparison.csv",candidate=fam_df["family"], chosen=fam_df["chosen_by_cv"]),
        strat.assign(scope="LR (search strategy)", source="search_strategy_comparison.csv",candidate=strat["strategy"],
                     chosen=strat["strategy"].eq(win["strategy"]),test_R2=strat["test_R2"]),
    ], ignore_index=True)
    keep = ["scope", "candidate", "best_cv_RMSE", "test_RMSE", "test_MAE", "test_R2", "chosen", "source"]
    sl = sl[[c for c in keep if c in sl.columns]].round(4)
    sl.to_csv(OUTPUT_DIR / "linear_regression_shortlist.csv", index=False)
    print("LR internal shortlist (within-family + within-search-strategy only)")
    print(sl.to_string(index=False))
    print("\nThe `chosen` column marks the CV winner in this file's scope only.")
    print(LINE + "\n")

    # 7. Generalisation
    print(LINE)
    print("7. Generalisation (train vs test)")
    tr_b = score_all(y_train, base.predict(X_train))
    tr_t = score_all(y_train, tuned.predict(X_train))
    gen = pd.DataFrame({"train_RMSE": [tr_b["RMSE"], tr_t["RMSE"]], "test_RMSE": [b["RMSE"], a["RMSE"]],"train_R2": [tr_b["R2"], tr_t["R2"]], "test_R2": [b["R2"], a["R2"]]},index=["base", "tuned"]).round(3)
    gen.to_csv(OUTPUT_DIR / "train_vs_test.csv")
    print(gen.to_string())
    print("A big train-test gap = over-fitting; similar values with a low R2 = the limit is the model/data.")
    print(LINE + "\n")

    # 8. Interpretability
    print(LINE)
    print("8. Key drivers of sales")
    inn = inner(tuned)
    coef = pd.Series(inn.named_steps["reg"].coef_, index=feature_names_of(inn, cols))
    ols_cols = [c for c in cols if not c.startswith("Product_Subcategory_")]
    reference = [X_train[[c for c in ols_cols if c.startswith(p)]].sum().idxmax() for p in GROUP_PREFIXES]
    ols_cols = [c for c in ols_cols if c not in reference]
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_train)), X_train[ols_cols].to_numpy()]))
    print(f"OLS design check: {len(ols_cols) + 1} columns incl. intercept, rank {rank} "
          f"-> {'full rank, coefficients are identifiable' if rank == len(ols_cols) + 1 else 'RANK DEFICIENT'}")
    print(f"Reference levels (coefficients are relative to these): {', '.join(reference)}")
    assert rank == len(ols_cols) + 1, "OLS design is collinear - coefficients would be meaningless"
    ols = LinearRegression().fit(X_train[ols_cols], y_train)
    bc = []
    for _ in range(N_BOOT_COEF):
        idx = rng.integers(0, len(X_train), len(X_train))
        bc.append(LinearRegression().fit(X_train[ols_cols].iloc[idx], y_train.iloc[idx]).coef_)
    bc = np.array(bc)
    drivers = pd.DataFrame({"coef_units": pd.Series(ols.coef_, index=ols_cols),"ci_low": np.percentile(bc, 2.5, axis=0), "ci_high": np.percentile(bc, 97.5, axis=0)})
    drivers["reliable"] = (drivers.ci_low > 0) | (drivers.ci_high < 0)
    drivers = drivers.reindex(drivers.coef_units.abs().sort_values(ascending=False).index)
    drivers.to_csv(OUTPUT_DIR / "coefficients_ols_bootstrap.csv")
    coef.sort_values(key=abs, ascending=False).to_csv(OUTPUT_DIR / "coefficients_tuned.csv", header=["coef"])

    print("OLS coefficients. Numeric inputs: units per +1 std. Promotion/Holiday: effect of 0 -> 1.\nCategory / store / weather: units vs the reference level.\n")
    print(drivers.head(10).round(3).to_string())
    print(f"Inputs with a reliable (CI excludes 0) effect: {int(drivers.reliable.sum())} of {len(drivers)}")

    perm = permutation_importance(tuned, X_test, y_test, scoring="neg_root_mean_squared_error",n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=cols).sort_values(ascending=False)
    imp.to_csv(OUTPUT_DIR / "permutation_importance.csv", header=["rmse_increase"])
    print("\nPermutation importance (RMSE increase when the input is shuffled):")
    print(imp.head(8).round(3).to_string())

    summary = pd.DataFrame(index=cols)
    summary["ols_coef"] = drivers.coef_units
    summary["ols_ci_low"], summary["ols_ci_high"] = drivers.ci_low, drivers.ci_high
    summary["ols_reliable"] = drivers.reliable
    summary["tuned_coef"] = coef.reindex(cols)
    summary["permutation_rmse_increase"] = imp
    summary.sort_values("permutation_rmse_increase", ascending=False).to_csv(OUTPUT_DIR / "feature_summary.csv")
    print(LINE + "\n")

    # 9. Error analysis
    print(LINE)
    print("9. Error analysis")
    resid = yt - pred
    print(f"Mean residual (bias): {-resid.mean():+.2f} units  (0 = no systematic over/under-forecast)")
    r_ph, p_ph = stats.spearmanr(pred, np.abs(resid))
    print(f"Error grows with predicted size? Spearman(|residual|, prediction) = {r_ph:.2f} (p={p_ph:.1e})"
          f"{'  -> yes, big sellers are harder to predict' if r_ph > 0.1 else ''}")
    print(f"Residual skewness {stats.skew(resid):.2f}, excess kurtosis {stats.kurtosis(resid):.2f} "
          "(0 / 0 would be perfectly normal)")
    print(f"Over-forecast (pred > actual): {np.mean(resid < 0):.1%} of rows | under-forecast: {np.mean(resid > 0):.1%}")
    big = np.abs(resid) > 2 * a["MAE"]
    print(f"Large misses (> 2 x MAE = {2 * a['MAE']:.1f} units): {big.mean():.1%} of rows; their average actual sales {yt[big].mean():.1f} vs {yt[~big].mean():.1f} for the rest")

    slices = []
    for prefix in GROUP_PREFIXES:
        label = decode_group(X_test, prefix)
        for val in sorted(label.unique()):
            m = (label == val).to_numpy()
            if m.sum() >= 30:
                s = score_all(yt[m], pred[m])
                slices.append({"slice": prefix.rstrip("_"), "value": val, "rows": int(m.sum()),"MAE": s["MAE"], "RMSE": s["RMSE"], "R2": s["R2"], "Bias": s["Bias"]})
    dts = pd.to_datetime(date_test).reset_index(drop=True)
    for i, chunk in enumerate(np.array_split(np.arange(len(dts)), 3), 1):
        s = score_all(yt[chunk], pred[chunk])
        slices.append({"slice": "Time period", "value": f"T{i}: {dts[chunk[0]].date()} to {dts[chunk[-1]].date()}","rows": len(chunk), "MAE": s["MAE"], "RMSE": s["RMSE"], "R2": s["R2"], "Bias": s["Bias"]})
    rob = pd.DataFrame(slices).round(3)
    rob.to_csv(OUTPUT_DIR / "robustness_by_slice.csv", index=False)
    print("\nRobustness by slice (large gaps = bias / weak spots):")
    print(rob.to_string(index=False))
    print("Time periods show whether error grows as the data moves away from the training dates (drift).")

    pd.DataFrame({"Date": date_test.values, "Actual": yt, "Predicted": pred.round(1),"AbsError": np.abs(resid).round(1)}).sort_values("AbsError", ascending=False) \
        .head(20).to_csv(OUTPUT_DIR / "worst_predictions.csv", index=False)
    pd.DataFrame({"Date": date_test.values, "Transaction_ID": meta_test["Transaction_ID"].values,
                  "Store_ID": meta_test["Store_ID"].values, "Product_ID": meta_test["Product_ID"].values,
                  "Actual_Units": yt, "Predicted_Units": pred.round(2), "Error": (pred - yt).round(2),
                  "Predicted_Units_Base": pred_base.round(2)}).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    print(LINE + "\n")

    # 10. Plots
    print(LINE)
    print("10. Plots")
    _save_plots(yt, pred, resid, drivers, imp, results, trials, base_cv)
    print(f"Saved to {OUTPUT_DIR}")
    print(LINE + "\n")

    # 11. Summary + save
    print(LINE)
    print("11. Summary and saving")
    print(f"Base OLS : RMSE {b['RMSE']:.3f} | MAE {b['MAE']:.3f} | R2 {b['R2']:.3f}")
    print(f"Tuned    : RMSE {a['RMSE']:.3f} | MAE {a['MAE']:.3f} | R2 {a['R2']:.3f}  (RMSE change {a['RMSE'] - b['RMSE']:+.3f})")
    if a["R2"] < 0.6:
        print("A linear model leaves much variance unexplained -> motivates non-linear models (MLP / XGBoost / RF).")
    joblib.dump({"model": tuned, "features": cols, "baseline": base, "metrics": results}, MODEL_FILE)
    write_metrics_json(OUTPUT_DIR / "metrics.json", model="linear_regression", n_train=len(X_train),
                       n_test=len(X_test), n_features=X_train.shape[1], test_dates=date_test,
                       base_params=hp["before_tuning"].to_dict(), tuned_params=hp["after_tuning"].to_dict(),
                       search_desc=f"RandomizedSearchCV ({N_ITER_SEARCH} candidates, TimeSeriesSplit)",
                       cv_rmse_base=base_cv["cv_RMSE"], cv_rmse_tuned=best_cv, test_metrics=results,
                       boot_ci=(lo, hi), paired_ci=(dlo, dhi), strategies=strat.to_dict("records"),
                       families=fam_df.to_dict("records"), leakage=leak, model_file=MODEL_FILE,
                       output_dir=OUTPUT_DIR, missing_data=missing_md, shortlist=sl.to_dict("records"))
    print(f"Model saved   : {MODEL_FILE}")
    print(f"Reports saved : {OUTPUT_DIR}")
    print(LINE + "\n")
    return tuned

# PLOTS
def _save_plots(y, pred, resid, drivers, imp, results, trials, base_cv):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, pred, s=5, alpha=0.3)
    lim = [0, max(y.max(), pred.max())]
    ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
    ax.set(xlabel="Actual units sold", ylabel="Predicted units sold", title="Actual vs predicted (test set)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(pred, resid, s=5, alpha=0.3); ax.axhline(0, color="r", lw=1)
    ax.set(xlabel="Predicted units", ylabel="Residual (actual - predicted)", title="Residuals vs predicted")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "residuals_vs_predicted.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    axs[0].hist(resid, bins=50, color="#2a7ab0"); axs[0].set(title="Residual distribution", xlabel="Residual (units)")
    stats.probplot(resid, dist="norm", plot=axs[1]); axs[1].set_title("Q-Q plot of residuals")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "residual_distribution.png", dpi=150); plt.close(fig)

    t = drivers.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(t.index, t.coef_units, xerr=[t.coef_units - t.ci_low, t.ci_high - t.coef_units],color=np.where(t.coef_units > 0, "#2a7ab0", "#c0504d"), capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title="Top drivers of units sold (OLS, 95% bootstrap CI)", xlabel="units sold (see notes on units per input)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "top_coefficients.png", dpi=150); plt.close(fig)

    t = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(t.index, t.values, color="#2a7ab0")
    ax.set(title="Permutation importance", xlabel="RMSE increase when shuffled")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "permutation_importance.png", dpi=150); plt.close(fig)

    m = pd.DataFrame({k: results[k] for k in ("base", "tuned")}).T[["MAE", "RMSE"]]
    ax = m.plot.bar(figsize=(6, 4), rot=0)
    ax.set_title("Base OLS vs tuned (test set, lower = better)")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "tuning_before_after.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(range(1, len(trials) + 1), trials["cv_RMSE"].values, s=20, label="tuning trials (ranked)")
    ax.axhline(base_cv["cv_RMSE"], color="r", ls="--", label="before tuning (plain OLS)")
    ax.axhline(trials["cv_RMSE"].min(), color="g", ls="--", label="best after tuning")
    ax.set(xlabel="trial rank (1 = best)", ylabel="CV RMSE", title="Tuning trials vs plain OLS"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "tuning_trials.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    train_linear_regression()