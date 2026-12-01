"""Model comparison tab: the 8 saved models (4 algorithms x default / tuned) with filters, charts and tuning parameters.

Scores come from the *_results.json files written by the model scripts, so the table matches the pipeline output.
Graphs use the saved model files, scored on the held-out test rows.
"""
import inspect
from math import prod

import numpy as np
import pandas as pd
import streamlit as st

from . import charts, predictor, results
from .config import CV_FOLDS, DATE_COL, FEATURES, N_ITER, TEST_FILE, VARIANTS

# ─────────────────────────────────────────────
# SEARCH SPACES (copy of the grids in the model scripts, used only for display: keep them in sync)
# ─────────────────────────────────────────────
# Ridge = linear regression + L2 regularization; alpha is the strength (wide log-scale range)
PARAM_GRID_LINEAR = {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}

# Most of these limit how complex each tree can get (regularization): max_depth, min_samples_split, min_samples_leaf.
# max_features and max_samples make the trees more different from each other, which is what makes a forest
# better than a single tree.
PARAM_GRID_RF = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 3, 5, 10],
    "max_features": [0.3, 0.5, 0.7, 1.0],
    "max_samples": [0.5, 0.8, None],
}

# Regularization comes from: max_depth, min_child_weight, gamma (limit the tree), subsample and colsample_bytree
# (each tree sees only part of the data), reg_alpha and reg_lambda (L1 / L2 penalty on the leaf values).
# Units_Sold is a count, so count:poisson is tried next to the normal squared error objective.
PARAM_GRID_XGB = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 5, 10],
    "gamma": [0, 0.1, 0.5],
    "reg_alpha": [0, 0.1, 1.0],
    "reg_lambda": [1, 5, 10],
    "objective": ["reg:squarederror", "count:poisson"],
}

# "regressor__" because the MLP sits inside TransformedTargetRegressor (see make_mlp in mlp_model.py).
# alpha is the L2 regularization; early_stopping (set on the estimator) is another form of regularization.
PARAM_GRID_MLP = {
    "regressor__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64, 32)],
    "regressor__activation": ["relu", "tanh"],
    "regressor__alpha": [0.0001, 0.001, 0.01],
    "regressor__learning_rate_init": [0.001, 0.01],
}

# ─────────────────────────────────────────────
# DESCRIPTIONS USED BY THE DASHBOARD
# ─────────────────────────────────────────────
# Keys are the dashboard model names (same as config.MODELS)
TUNING = {
    "Linear Regression": {
        "search": "GridSearchCV", "grid": PARAM_GRID_LINEAR,
        "default_estimator": "LinearRegression (ordinary least squares, no regularization)",
        "tuned_estimator": "Ridge (linear regression + L2 penalty)",
        "fixed": [],
    },
    "Random Forest": {
        "search": "RandomizedSearchCV", "grid": PARAM_GRID_RF,
        "default_estimator": "RandomForestRegressor (library defaults)",
        "tuned_estimator": "RandomForestRegressor",
        "fixed": ["random_state = 42", "n_jobs = -1"],
    },
    "XGBoost": {
        "search": "RandomizedSearchCV", "grid": PARAM_GRID_XGB,
        "default_estimator": "XGBRegressor (library defaults)",
        "tuned_estimator": "XGBRegressor",
        "fixed": ["random_state = 42", "n_jobs = -1"],
    },
    "MLP": {
        "search": "RandomizedSearchCV", "grid": PARAM_GRID_MLP,
        "default_estimator": "MLPRegressor in a TransformedTargetRegressor (library defaults, max_iter = 200)",
        "tuned_estimator": "MLPRegressor in a TransformedTargetRegressor",
        "fixed": ["max_iter = 500", "early_stopping = True (10% of each training fold held out)",
                  "n_iter_no_change = 10", "target Units_Sold scaled with StandardScaler", "random_state = 42"],
    },
}

# Library defaults of the tuned parameters (what the "Default" model uses)
DEFAULT_VALUES = {
    "Linear Regression": {"alpha": "none (no penalty)"},
    "Random Forest": {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1,
                      "max_features": 1.0, "max_samples": None},
    "XGBoost": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0,
                "colsample_bytree": 1.0, "min_child_weight": 1, "gamma": 0, "reg_alpha": 0, "reg_lambda": 1,
                "objective": "reg:squarederror"},
    "MLP": {"hidden_layer_sizes": (100,), "activation": "relu", "alpha": 0.0001, "learning_rate_init": 0.001},
}

PARAM_NOTES = {
    "alpha": "L2 regularization strength (higher = simpler, smoother model)",
    "n_estimators": "Number of trees / boosting rounds",
    "max_depth": "Maximum depth of each tree (limits complexity)",
    "min_samples_split": "Minimum samples needed to split a node",
    "min_samples_leaf": "Minimum samples that must remain in a leaf",
    "max_features": "Share of features each split may look at",
    "max_samples": "Share of rows each tree is trained on (None = all)",
    "learning_rate": "Step size of every boosting round (smaller = slower, steadier)",
    "subsample": "Share of rows used to grow each tree",
    "colsample_bytree": "Share of features used to grow each tree",
    "min_child_weight": "Minimum total weight in a leaf (higher = more cautious)",
    "gamma": "Minimum loss reduction required to make a split",
    "reg_alpha": "L1 penalty on the leaf values",
    "reg_lambda": "L2 penalty on the leaf values",
    "objective": "Loss function (squared error, or Poisson for counts)",
    "hidden_layer_sizes": "Neurons in each hidden layer",
    "activation": "Activation function of the hidden layers",
    "learning_rate_init": "Initial learning rate of the Adam optimizer",
}


def n_combinations(grid):
    """Number of different parameter combinations in a grid."""
    return prod(len(v) for v in grid.values())


def n_combinations(grid):
    return prod(len(v) for v in grid.values())


try:                                   # newer Streamlit uses width="stretch"; older versions use use_container_width
    STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.altair_chart).parameters else {"use_container_width": True}
except Exception:
    STRETCH = {"use_container_width": True}

TABLE_COLS = ["Rank", "Model", "Version"] + results.METRICS + ["Train R²", "R² gap"]
METRIC_TITLES = {"MAE": "MAE (units)", "MSE": "MSE (units²)", "RMSE": "RMSE (units)", "R²": "R²", "MAPE": "MAPE (%)",
                 "WAPE": "WAPE (%)", "MedAE": "MedAE (units)", "Bias": "Bias (units, + = over-predicts)"}
METRIC_HELP = {"MAE": "average size of the error", "MSE": "average squared error", "RMSE": "like MAE but punishes big misses",
               "R²": "share of the variation explained (1 = perfect)", "MAPE": "average error as % of each actual value",
               "WAPE": "total error as % of total sales", "MedAE": "the typical (median) error",
               "Bias": "average over / under-prediction (0 is best)"}


def show_image(path, caption=None):
    try:
        st.image(str(path), caption=caption, width="stretch")
    except Exception:                  # older Streamlit
        st.image(str(path), caption=caption, use_container_width=True)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def comparison_tab(meta, X, y):
    scores, missing = results.load_scores()
    if scores.empty:
        st.info("No saved model results found yet. Train the models first:")
        st.code("python src/backend/pipeline.py", language="bash")
        return
    if missing:
        st.warning("Not in the comparison (no saved results): " + ", ".join(missing)
                   + ". Re-run `python src/backend/pipeline.py` to train them.")

    best = scores.iloc[0]
    st.success(f"🏆 Best model on the test set: **{best['Variant']}** "
               f"(RMSE {best['RMSE']:.3f}, MAE {best['MAE']:.3f}, R² {best['R²']:.3f}).")

    _scores_section(scores)
    st.divider()
    _detail_section(scores, meta, X, y)


# ─────────────────────────────────────────────
# Part 1: score table + comparison charts
# ─────────────────────────────────────────────
def _styled(df):
    """Format the numbers and highlight the best value of every metric column (green)."""
    fmt = dict(results.METRIC_FORMAT)
    fmt.update({"Train R²": "{:.4f}", "R² gap": "{:+.4f}"})
    try:
        sty = df.style.format(fmt)
        for m in results.METRICS:
            best = results.best_in_column(df, m)
            sty = sty.apply(lambda col, b=best: ["background-color: rgba(44,160,44,0.30); font-weight: 600" if i == b else ""
                                                 for i in col.index], subset=[m])
        return sty
    except Exception:                  # no Styler available: plain table
        return df


def _scores_section(scores):
    st.subheader("Model scores")
    st.caption("Every model is scored on the same held-out latest dates (the test set). Lower is better for MAE, MSE, RMSE, "
               "MAPE, WAPE and MedAE; higher for R²; Bias is best near 0. Rank is by test RMSE.")

    families = list(dict.fromkeys(scores["Model"]))
    f1, f2 = st.columns([1, 1.4])
    version = f1.radio("Versions to show", [f"All ({len(scores)})", "Default", "Tuned"], horizontal=True)
    chosen = f2.multiselect("Models", families, default=families)

    view = scores.copy()
    if version in ("Default", "Tuned"):
        view = view[view["Version"] == version]
    if chosen:
        view = view[view["Model"].isin(chosen)]
    view = view.reset_index(drop=True)
    if view.empty:
        st.info("No models match these filters.")
        return

    st.dataframe(_styled(view[TABLE_COLS]), hide_index=True, **STRETCH, height=min(35 * (len(view) + 1) + 3, 400))
    st.caption("Green = best value in each column among the rows shown. Train R² and the R² gap (train - test) help spot overfitting. "
               "Linear Regression (Tuned) is a Ridge regression.")
    st.download_button("Download this table (CSV)", view[TABLE_COLS].to_csv(index=False), "model_scores.csv", "text/csv")

    # Charts follow the filters above
    metric = st.selectbox("Metric to compare", results.METRICS, index=results.METRICS.index("RMSE"),
                          format_func=lambda m: f"{m}: {METRIC_HELP[m]}")
    mode = "max" if metric == "R²" else "abs" if metric == "Bias" else "min"
    fmt = ".2f" if metric in ("MAPE", "WAPE", "MSE") else ".3f" if metric != "R²" else ".4f"

    h = charts._chart_height(len(view))      # same height for every chart so the rows line up
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{metric} by model**")
        st.altair_chart(charts.metric_compare(view, metric, METRIC_TITLES[metric], mode=mode, fmt=fmt, height=h), **STRETCH)
        st.caption("Green outline = best. Grey = default settings, blue = tuned.")
    with right:
        st.markdown("**Overfitting check: train vs test R²**")
        st.altair_chart(charts.train_vs_test_r2(view, height=h), **STRETCH)
        st.caption("A long line means the model fits the training data much better than new data.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Did tuning help? (test RMSE)**")
        effect = results.tuning_effect(scores[scores["Model"].isin(chosen)] if chosen else scores)
        if effect.empty:
            st.caption("Needs both the default and the tuned version of a model.")
        else:
            st.altair_chart(charts.tuning_effect(effect, height=h), **STRETCH)
            st.caption("Negative = the tuned model has a lower error than the default one.")
    with right:
        st.markdown("**Scorecard: rank on every metric**")
        st.altair_chart(charts.rank_heatmap(results.rank_table(view), list(view["Variant"]), results.METRICS, height=h), **STRETCH)
        st.caption("1 = best among the models shown (green).")


# ─────────────────────────────────────────────
# Part 2: one model in detail (defaults to the best one)
# ─────────────────────────────────────────────
def _grouped_importance(model, X, y, n_repeats=3, sample=2000, seed=42):
    """Increase in RMSE when one feature (all its one-hot columns together) is shuffled."""
    rng = np.random.default_rng(seed)
    Xs = X.sample(min(sample, len(X)), random_state=seed)
    ys = y.loc[Xs.index].to_numpy(float)
    base = np.sqrt(np.mean((model.predict(Xs) - ys) ** 2))
    out = {}
    for f in FEATURES:
        cols = [c for c in Xs.columns if c == f or c.startswith(f + "_")]
        inc = []
        for _ in range(n_repeats):
            Xp = Xs.copy()
            Xp[cols] = Xs[cols].iloc[rng.permutation(len(Xs))].to_numpy()
            inc.append(np.sqrt(np.mean((model.predict(Xp) - ys) ** 2)) - base)
        out[f] = float(np.mean(inc))
    return pd.DataFrame({"Feature": list(out), "RMSE increase": list(out.values())}).sort_values("RMSE increase", ascending=False)


@st.cache_data(show_spinner="Measuring feature importance (shuffling each feature)...")
def _importance(name, model_mtime, data_stamp, _X, _y):
    spec = next(v for v in VARIANTS if v.name == name)
    return _grouped_importance(predictor.get_variant(spec), _X, _y)


def _detail_section(scores, meta, X, y):
    st.subheader("Model details")
    st.caption("Starts on the best model. Pick another model or version to see its graphs and tuning parameters.")

    have = {v.name: v for v in predictor.available_variants()}
    variants = [v for v in VARIANTS if v.name in have and v.name in set(scores["Variant"])]
    if not variants:
        st.info("No saved model files found for the models above.")
        return
    best = scores[scores["Variant"].isin([v.name for v in variants])].iloc[0]

    families = list(dict.fromkeys(v.family for v in variants))
    a, b = st.columns(2)
    family = a.selectbox("Model", families, index=families.index(best["Model"]),
                         format_func=lambda f: f"{f} (best)" if f == best["Model"] else f)
    versions = [v.version for v in variants if v.family == family]
    wanted = best["Version"] if family == best["Model"] else "Tuned"
    version = b.selectbox("Version", versions, index=versions.index(wanted) if wanted in versions else 0,
                          format_func=lambda v: f"{v} (best)" if family == best["Model"] and v == best["Version"] else v)
    spec = next(v for v in variants if v.family == family and v.version == version)

    row = scores[scores["Variant"] == spec.name].iloc[0]
    default_row = None
    if version == "Tuned":
        d = scores[(scores["Model"] == family) & (scores["Version"] == "Default")]
        default_row = d.iloc[0] if len(d) else None
    st.markdown(f"#### {spec.name}" + (" 🏆" if spec.name == best["Variant"] else ""))
    _summary_cards(row, default_row)

    stamp = TEST_FILE.stat().st_mtime
    pred = predictor.predict_variant(spec, X, stamp)
    actual = y.to_numpy(float)
    sample = np.random.default_rng(0).choice(len(actual), min(3000, len(actual)), replace=False)

    t1, t2, t3, t4, t5 = st.tabs(["📈 Predictions", "🧭 Over time & segments", "🧠 Feature importance",
                                  "⚙️ Tuning parameters", "📉 Training curves"])
    with t1:
        _predictions_tab(actual, pred, sample)
    with t2:
        _segments_tab(meta, X, actual, pred)
    with t3:
        imp = _importance(spec.name, spec.model_file.stat().st_mtime, stamp, X, y)
        st.markdown("**Feature importance** (RMSE increase when the feature is shuffled)")
        st.altair_chart(charts.bar_h(imp, "Feature", "RMSE increase", "RMSE increase (units)", "#2a7ab0"), **STRETCH)
        st.caption(f"Permutation importance of {spec.name} on a 2,000-row sample of the test set (3 shuffles per feature, "
                   "one-hot columns of a feature shuffled together). A bigger bar = the model relies on that feature more.")
    with t4:
        _tuning_tab(family, spec, scores)
    with t5:
        _curves_tab(family)


def _summary_cards(row, default_row):
    items = [("RMSE", "{:.3f}", True), ("MAE", "{:.3f}", True), ("R²", "{:.4f}", False), ("WAPE", "{:.2f}%", True), ("Bias", "{:+.3f}", None)]
    for col, (m, f, lower) in zip(st.columns(len(items)), items):
        if default_row is None or lower is None:
            col.metric(m, f.format(row[m]))
        else:
            delta = row[m] - default_row[m]
            col.metric(m, f.format(row[m]), f"{delta:+.4f}".rstrip("0").rstrip(".") + " vs default", delta_color="inverse" if lower else "normal")
    st.caption("Test-set scores." + (" Arrows compare with the default version of this model." if default_row is not None else ""))


def _predictions_tab(actual, pred, sample):
    a, b = st.columns(2)
    a.markdown("**Actual vs predicted**")
    a.altair_chart(charts.actual_vs_predicted(actual[sample], pred[sample]), **STRETCH)
    a.caption("Points on the dashed line are perfect predictions.")
    b.markdown("**Residual distribution**")
    b.altair_chart(charts.residual_hist(actual, pred), **STRETCH)
    b.caption("Errors centred on 0 mean the model is not biased overall.")

    a, b = st.columns(2)
    a.markdown("**Residuals vs predicted**")
    a.altair_chart(charts.residual_scatter(pred[sample], pred[sample] - actual[sample]), **STRETCH)
    a.caption("A visible pattern (not a flat cloud around 0) means the model misses something systematic.")
    d = pd.DataFrame({"Actual": actual, "Predicted": pred})
    d["Decile"] = pd.qcut(d["Actual"].rank(method="first"), 10, labels=False) + 1
    calib = d.groupby("Decile")[["Actual", "Predicted"]].mean().reset_index().melt("Decile", var_name="Series", value_name="Units")
    b.markdown("**Average prediction by sales level**")
    b.altair_chart(charts.calibration(calib), **STRETCH)
    b.caption("If the predicted line is flatter than the actual line, the model under-predicts big sales and over-predicts small ones.")


def _segments_tab(meta, X, actual, pred):
    err = pd.DataFrame({
        "AbsError": np.abs(pred - actual),
        "Category": meta["Product_Category"].to_numpy(),
        "Store_Type": meta["Store_Type"].to_numpy(),
        "Promotion": np.where(X["Promotion"].to_numpy() == 1, "Promotion", "No promotion"),
        "Holiday": np.where(X["Holiday"].to_numpy() == 1, "Holiday", "Not a holiday"),
        "Month": pd.to_datetime(meta[DATE_COL]).dt.strftime("%Y-%m").to_numpy()})

    def mae_by(col):
        return err.groupby(col)["AbsError"].agg(MAE="mean", Records="size").reset_index().rename(columns={col: "Segment"})

    daily = (pd.DataFrame({"Date": pd.to_datetime(meta[DATE_COL]).to_numpy(), "Actual": actual, "Predicted": pred})
             .groupby("Date").mean().sort_index())
    smooth = st.checkbox("Smooth with a 7-day average", value=True)
    if smooth:
        daily = daily.rolling(7, min_periods=1).mean()
    st.markdown("**Average daily units sold: actual vs predicted**")
    st.altair_chart(charts.daily_trend(daily.reset_index().melt("Date", var_name="Series", value_name="Units")), **STRETCH)

    a, b = st.columns(2)
    a.markdown("**Error by category (MAE)**")
    a.altair_chart(charts.bar_h(mae_by("Category"), "Segment", "MAE", "MAE (units)"), **STRETCH)
    b.markdown("**Error by store type (MAE)**")
    b.altair_chart(charts.bar_h(mae_by("Store_Type"), "Segment", "MAE", "MAE (units)"), **STRETCH)

    a, b = st.columns(2)
    a.markdown("**Error with / without promotion and holiday (MAE)**")
    cond = pd.concat([mae_by("Promotion"), mae_by("Holiday")], ignore_index=True)
    a.altair_chart(charts.bar_h(cond, "Segment", "MAE", "MAE (units)"), **STRETCH)
    b.markdown("**Error by month (MAE)**")
    b.altair_chart(charts.monthly_error(mae_by("Month").rename(columns={"Segment": "Month"})), **STRETCH)


# ─────────────────────────────────────────────
# Tuning parameters
# ─────────────────────────────────────────────
def _tuning_tab(family, spec, scores):
    info = TUNING[family]
    grid = info["grid"]
    combos = n_combinations(grid)
    randomized = info["search"] == "RandomizedSearchCV"
    tried = min(N_ITER, combos) if randomized else combos
    tuned_spec = next(v for v in VARIANTS if v.family == family and v.version == "Tuned")
    chosen = results.best_params(tuned_spec)

    st.markdown(f"**{family}: how it was tuned**")
    c = st.columns([1.6, 1, 1, 1])
    c[0].markdown(                      # st.metric cuts long text with "...", so draw the same card with a smaller font
        '<div style="background:rgba(128,128,128,0.08);border-radius:10px;padding:12px 16px;min-height:96px">'
        '<div style="font-size:0.875rem;opacity:0.8">Search method</div>'
        f'<div style="font-size:1.6rem;line-height:1.5;word-break:break-word">{info["search"]}</div></div>',
        unsafe_allow_html=True)
    c[1].metric("Combinations tried", f"{tried:,}")
    c[2].metric("Possible combinations", f"{combos:,}")
    c[3].metric("Cross-validation", f"{CV_FOLDS} folds")
    st.caption(("Random sample of the parameter space" if randomized else "Every combination was tried")
               + f" · {CV_FOLDS}-fold time-ordered cross-validation (each fold trains on the past and validates on the next block of dates)"
               f" · scored by mean squared error · {tried * CV_FOLDS:,} model fits, then the best setting is refitted on all training rows.")
    st.markdown(f"**Default model:** {info['default_estimator']}  \n**Tuned model:** {info['tuned_estimator']}")

    rows = []
    for p, values in grid.items():
        short = p.split("__")[-1]
        rows.append({"Parameter": short, "What it controls": PARAM_NOTES.get(short, ""),
                     "Values tried": ", ".join(results.fmt_value(v) for v in values),
                     "Default": results.fmt_value(DEFAULT_VALUES[family].get(short, "-")),
                     "Chosen by the search": results.fmt_value(chosen[p]) if p in chosen else "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    if not chosen:
        st.warning(f"No saved best parameters for {family} (Tuned). Re-run the pipeline to create them.")
    if info["fixed"]:
        st.markdown("**Fixed settings (not searched):** " + " · ".join(info["fixed"]))

    effect = results.tuning_effect(scores[scores["Model"] == family])
    if len(effect):
        r = effect.iloc[0]
        better = r["Change"] < 0
        (st.success if better else st.warning)(
            f"Test RMSE {r['Default RMSE']:.3f} → {r['Tuned RMSE']:.3f} ({r['Change']:+.1f}%): "
            + ("tuning lowered the error." if better else "tuning did not lower the error on the test set."))

    with st.expander("Best parameters of every model"):
        allp = []
        for v in VARIANTS:
            if v.version == "Tuned":
                bp = results.best_params(v)
                allp.append({"Model": v.family, "Best parameters": ", ".join(f"{k.split('__')[-1]} = {results.fmt_value(val)}" for k, val in bp.items()) or "-"})
        st.dataframe(pd.DataFrame(allp), hide_index=True, **STRETCH)
    with st.expander(f"All parameters of {spec.name}"):
        try:
            st.json({k: results.fmt_value(v) for k, v in predictor.get_variant(spec).estimator.get_params().items()})
        except Exception as e:
            st.caption(f"Could not read the parameters: {e}")


# ─────────────────────────────────────────────
# Training curves saved by the model scripts (PNG files, tuned models only)
# ─────────────────────────────────────────────
def _curves_tab(family):
    tuned = next(v for v in VARIANTS if v.family == family and v.version == "Tuned")
    folder = tuned.model_file.parent
    found = [("Learning curve (R² vs training size)", folder / f"{tuned.plot_prefix}_learning_curve.png")]
    found += [(f"Validation curve: {p.stem.split('validation_curve_')[-1]}", p)
              for p in sorted(folder.glob(f"{tuned.plot_prefix}_validation_curve_*.png"))]
    found.append(("Loss curve", folder / f"{tuned.plot_prefix}_loss_curve.png"))
    found = [(t, p) for t, p in found if p.exists()]
    st.caption(f"Saved by the pipeline for the tuned {family} model (they are not made for default models).")
    if not found:
        st.info("No curve images found. Re-run the pipeline to create them.")
        return
    cols = st.columns(2)
    for i, (title, path) in enumerate(found):
        with cols[i % 2]:
            st.markdown(f"**{title}**")
            show_image(path)