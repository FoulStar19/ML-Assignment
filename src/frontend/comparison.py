"""Model comparison tab: the 9 saved models (4 algorithms x default / tuned + the Linear Regression baseline) with filters, charts and tuning parameters.

Scores come from the *_results.json files written by the model scripts, so the table matches the pipeline output.
Graphs use the saved model files, scored on the held-out test rows.
"""
import inspect
from math import prod

import numpy as np
import pandas as pd
import streamlit as st

from . import charts, predictor, recommender as rec, results
from .charts import cards
from .config import CV_FOLDS, DATE_COL, FEATURES, N_ITER, TEST_FILE, VARIANTS
# The grids below are imported from the model scripts, so what is shown is exactly what was searched
from model.random_forest.random_forest_model import PARAM_GRID_RF
from model.xgboost.xgboost_model import PARAM_GRID_XGB
from model.mlp.mlp_model import PARAM_GRID_MLP
from model.svr.svr_model import PARAM_DIST_SVR

# ─────────────────────────────────────────────
# SEARCH SPACES (used only for display; all four are imported from the model scripts, so nothing to keep in sync)
# ─────────────────────────────────────────────
# SVR: "regressor__" because the SVR sits inside TransformedTargetRegressor (see make_svr in svr_model.py).
# C and epsilon are log-uniform distributions (not a fixed list), so they are shown as a text range.
def _display_values(v):
    if hasattr(v, "rvs"):                                   # a scipy distribution, e.g. loguniform(0.1, 100)
        low, high = v.args[:2]
        return [f"{low:g} to {high:g} (log-uniform)"]
    return list(v)


PARAM_GRID_SVR = {k: _display_values(v) for k, v in PARAM_DIST_SVR.items()}

# Random Forest: PARAM_GRID_RF is imported from random_forest_model.py (see the imports above).

# XGBoost and MLP: PARAM_GRID_XGB / PARAM_GRID_MLP are imported from their model scripts (see the imports above).

# ─────────────────────────────────────────────
# DESCRIPTIONS USED BY THE DASHBOARD
# ─────────────────────────────────────────────
# Keys are the dashboard model names (same as config.MODELS)
TUNING = {
    "SVR": {
        "search": "RandomizedSearchCV", "grid": PARAM_GRID_SVR, "continuous": True,   # C / epsilon are continuous ranges
        "default_estimator": "SVR in a TransformedTargetRegressor (RBF kernel, C = 1, epsilon = 0.1, gamma = scale)",
        "tuned_estimator": "SVR in a TransformedTargetRegressor (RBF kernel)",
        "fixed": ["kernel = rbf", "cache_size = 1000", "target Units_Sold scaled with StandardScaler"],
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
    "SVR": {"C": 1.0, "epsilon": 0.1, "gamma": "scale"},
    "Random Forest": {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1,
                      "max_features": 1.0},
    "XGBoost": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0,
                "colsample_bytree": 1.0, "min_child_weight": 1, "gamma": 0, "reg_alpha": 0, "reg_lambda": 1,
                "objective": "reg:squarederror"},
    "MLP": {"hidden_layer_sizes": (100,), "activation": "relu", "alpha": 0.0001, "learning_rate_init": 0.001},
}

PARAM_NOTES = {
    "alpha": "L2 regularization strength (higher = simpler, smoother model)",
    "C": "Penalty for errors outside the epsilon tube (small = smoother, more regularised)",
    "epsilon": "Width of the tube in which errors are ignored (on the scaled Units_Sold)",
    "gamma": "Reach of one training point in the RBF kernel (large = wiggly, can overfit)",
    "n_estimators": "Number of trees / boosting rounds",
    "max_depth": "Maximum depth of each tree (limits complexity)",
    "min_samples_split": "Minimum samples needed to split a node",
    "min_samples_leaf": "Minimum samples that must remain in a leaf",
    "max_features": "Share of features each split may look at",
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


try:                                   # newer Streamlit uses width="stretch"; older versions use use_container_width
    STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.altair_chart).parameters else {"use_container_width": True}
except Exception:
    STRETCH = {"use_container_width": True}

TABLE_COLS = ["Rank", "Model", "Version"] + results.METRICS + ["Train R²", "R² gap", "CV RMSE", "CV std", "Fit time (s)", "Predict (ms/1k rows)"]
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
def comparison_tab(meta, X, y, rules=None):
    """`rules` = the inventory rules of the sidebar (used by the recommendation backtest); defaults if not given."""
    rules = rules or rec.Rules()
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
    _weekly_section()
    st.divider()
    _detail_section(scores, meta, X, y, rules)


# ─────────────────────────────────────────────
# Weekly totals: do the models beat the calendar alone? (from model/rolling_evaluation.py)
# ─────────────────────────────────────────────
def _weekly_section():
    st.markdown("### 📅 Weekly totals vs the calendar")
    summary, windows = results.load_rolling()
    if summary is None:
        st.info("The weekly-total scores are not available yet. Run `python src/backend/pipeline.py` "
                "(or `python model/rolling_evaluation.py`) to create them.")
        return
    labels = {"estimated": "Estimated inputs (honest forecast)", "actual": "Actual inputs (optimistic)"}
    modes = [m for m in labels if m in set(summary["Inputs"])]
    mode = st.radio("Inputs", modes, horizontal=True, format_func=labels.get,
                    help="Estimated: footfall, marketing and holidays replaced by the typical value of each calendar day, as the "
                         "reorder forecast does. Actual: the real values of each test row.")
    s = summary[summary["Inputs"] == mode].copy()
    s["Kind"] = np.where(s["Variant"].str.startswith(charts.CALENDAR), charts.CALENDAR, s["Version"])
    s = s.sort_values("Window WAPE %").reset_index(drop=True)
    cal, models = s[s["Kind"] == charts.CALENDAR], s[s["Kind"] != charts.CALENDAR]
    if cal.empty or models.empty:
        st.info("The saved weekly results have no calendar baseline; re-run `python model/rolling_evaluation.py`.")
        return
    season, top = float(cal["Window WAPE %"].iloc[0]), models.iloc[0]
    gap = season - float(top["Window WAPE %"])
    verdict = (f"**{top['Variant']}** has the lowest weekly-total error ({top['Window WAPE %']:.2f}% WAPE) against "
               f"{season:.2f}% for the month-of-year average, a lead of {gap:+.2f} points.")
    if gap > 0.5:
        st.success(verdict)
    elif gap > 0:
        st.info(verdict + " That is roughly level: the models add little over the calendar on aggregate demand.")
    else:
        st.warning(f"No model beats the calendar alone on weekly totals (best: {top['Variant']}, {top['Window WAPE %']:.2f}% vs {season:.2f}%).")
    cards([("Best model", top["Variant"], f"{int(top['Rolls'])} weekly windows"),
           ("Weekly WAPE", f"{top['Window WAPE %']:.2f}%", f"calendar baseline {season:.2f}%"),
           ("Weekly bias", f"{top['Window bias %']:+.2f}%", "negative = under-predicts"),
           ("Worst week", f"{top['Worst window error %']:.1f}%", "largest single-window error")])

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.altair_chart(charts.weekly_wape_bar(s), **STRETCH)
    with right:
        w = windows[(windows["Inputs"] == mode) & windows["Variant"].isin([top["Variant"], cal["Variant"].iloc[0]])]
        names = ["Actual", top["Variant"], "Month-of-year average"]
        long = pd.concat([w[w["Variant"] == top["Variant"]].assign(Series="Actual", Units=lambda d: d["Actual"]),
                          w[w["Variant"] == top["Variant"]].assign(Series=top["Variant"], Units=lambda d: d["Predicted"]),
                          w[w["Variant"] == cal["Variant"].iloc[0]].assign(Series="Month-of-year average", Units=lambda d: d["Predicted"])])
        st.altair_chart(charts.weekly_totals_line(long[["Start", "Series", "Units"]], names), **STRETCH)
    st.dataframe(s[["Variant", "Window WAPE %", "Window bias %", "Worst window error %", "Naive WAPE %"]], hide_index=True, **STRETCH,
                 column_config={c: st.column_config.NumberColumn(c, format="%.2f") for c in
                                ["Window WAPE %", "Window bias %", "Worst window error %", "Naive WAPE %"]})
    st.caption("Each 7-day window adds up the predicted and actual units of every transaction in it. The month-of-year average predicts the "
               "training average of that calendar month for every row, using no price, discount or footfall, so it shows how much of the "
               "pattern is seasonality alone. A model is worth its complexity only if it clearly beats it; the per-item advantage "
               "(which product in which store needs stock) is not measured by this table.")


# ─────────────────────────────────────────────
# Part 1: score table + comparison charts
# ─────────────────────────────────────────────
def _styled(df):
    """Format the numbers and highlight the best value of every metric column (green)."""
    fmt = dict(results.METRIC_FORMAT)
    fmt.update({"Train R²": "{:.4f}", "R² gap": "{:+.4f}", "CV RMSE": "{:.3f}", "CV std": "{:.3f}",
                "Fit time (s)": "{:,.2f}", "Predict (ms/1k rows)": "{:,.2f}"})
    try:
        sty = df.style.format(fmt, na_rep="–")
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
        view = view[view["Version"].isin([version, "Baseline"])]      # the baseline always stays in the table
    if chosen:
        view = view[view["Model"].isin(chosen)]
    view = view.reset_index(drop=True)
    if view.empty:
        st.info("No models match these filters.")
        return

    st.dataframe(_styled(view[TABLE_COLS]), hide_index=True, **STRETCH, height=min(35 * (len(view) + 1) + 3, 400))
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
        st.caption("Green outline = best. Grey = default settings, blue = tuned, orange = Linear Regression baseline.")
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

    st.markdown("**Beating the baseline? (test RMSE vs Linear Regression)**")
    check = results.baseline_check(scores)
    if chosen:
        check = check[check["Model"].isin(chosen)]
    if check.empty:
        st.caption("Needs the Linear Regression baseline results.")
    else:
        st.altair_chart(charts.baseline_change(check, height=charts._chart_height(len(check))), **STRETCH)
        st.caption("Negative (green) = lower error than the baseline. Red = no better than plain Linear Regression.")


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


def _detail_section(scores, meta, X, y, rules):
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

    t1, t2, t3, t4, t5, t6 = st.tabs(["📈 Predictions", "🧭 Over time & segments", "🧠 Feature importance",
                                      "⚙️ Tuning parameters", "📉 Training curves", "🎯 Recommendation accuracy"])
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
    with t6:
        _recommendation_tab(spec, meta, actual, pred, rules, X, stamp, [v for v in variants])


def _recommendation_tab(spec, meta, actual, pred, rules, X, stamp, variants):
    """Backtest of the stock recommendations: status from the forecast vs the status the actual sales would have given."""
    inventory = meta["Inventory_Level"].to_numpy(float)
    ev = rec.evaluate_recommendations(actual, pred, inventory, rules)
    pc, units = ev["per_class"], ev["units"]
    under = pc.loc[rec.UNDER]
    st.markdown(f"**How good are the stock recommendations of {spec.name}?**")
    st.caption("Every test record gets a status twice, with the same stock and the same rules (see the sidebar): once from the "
               "predicted demand (what the dashboard recommends) and once from the units that really sold (the right answer, "
               "known only afterwards). Real sales of a single day are noisy, so even a good forecast cannot match every record.")

    def pct(v):
        return "n/a" if v != v else f"{v:.1f}%"
    cards([("Status accuracy", f"{ev['accuracy']:.1%}",
            f"always saying '{ev['majority_label']}' would score {ev['majority_baseline']:.1%}"),
           ("Understocking found (recall)", pct(under["Recall"]),
            f"of {int(under['Right records']):,} records that really were understocked"),
           ("Understocking alerts correct (precision)", pct(under["Precision"]),
            f"of {int(under['Recommended records']):,} understocking alerts"),
           ("Units to replenish", f"{units['recommended_where_needed']:,}",
            f"{units['needed']:,} were needed; {units['recommended_where_not_needed']:,} more were advised where none was needed")])

    a, b = st.columns([1, 1.3])
    with a:
        st.markdown("**Recommended vs right status**")
        st.altair_chart(charts.confusion_matrix(ev["confusion"]), **STRETCH)
        st.caption("Rows: right status. Columns: what the forecast recommended. The diagonal is correct.")
    with b:
        st.markdown("**By status**")
        st.dataframe(pc.reset_index(), hide_index=True, **STRETCH, column_config={
            "Precision": st.column_config.NumberColumn("Precision (%)", format="%.1f"),
            "Recall": st.column_config.NumberColumn("Recall (%)", format="%.1f"),
            "F1": st.column_config.NumberColumn("F1 (%)", format="%.1f")})
        st.caption("Precision: how many of the advice given for a status was right. Recall: how many of the records that "
                   "really had that status were found. Missing an understocked item (low recall) is the costly mistake.")

    if st.checkbox("Compare the recommendation accuracy of every model (scores all models on the test period)"):
        rows = []
        for v in variants:
            e = rec.evaluate_recommendations(actual, predictor.predict_variant(v, X, stamp), inventory, rules)
            u = e["per_class"].loc[rec.UNDER]
            rows.append({"Model": v.name, "Status accuracy (%)": e["accuracy"] * 100,
                         "Understocking recall (%)": u["Recall"], "Understocking precision (%)": u["Precision"]})
        table = pd.DataFrame(rows).sort_values("Status accuracy (%)", ascending=False)
        st.dataframe(table, hide_index=True, **STRETCH, column_config={
            c: st.column_config.NumberColumn(format="%.1f") for c in table.columns if c != "Model"})


def _summary_cards(row, default_row):
    items = [("RMSE", "{:.3f}", True), ("MAE", "{:.3f}", True), ("R²", "{:.4f}", False), ("WAPE", "{:.2f}%", True), ("Bias", "{:+.3f}", None)]
    out = []
    for m, f, lower in items:
        if default_row is None or lower is None:
            out.append((m, f.format(row[m]), ""))
        else:                                   # green = better than the default version, red = worse
            delta = row[m] - default_row[m]
            tone = "" if delta == 0 else "good" if (delta < 0) == lower else "bad"
            out.append((m, f.format(row[m]), f"{delta:+.4f}".rstrip("0").rstrip(".") + " vs default", tone))
    cards(out, cols=len(items))                 # cards wrap long text; st.metric would cut it with "..."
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
    if family == "Linear Regression":
        st.info("Linear Regression is the baseline: one plain model with no hyperparameters, so nothing was tuned. "
                "The other models are compared against it.")
        return
    info = TUNING[family]
    grid = info["grid"]
    continuous = info.get("continuous", False)          # some parameters are ranges, so the space is unlimited
    combos = None if continuous else n_combinations(grid)
    randomized = info["search"] == "RandomizedSearchCV"
    tried = N_ITER if continuous else (min(N_ITER, combos) if randomized else combos)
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
    c[2].metric("Possible combinations", "unlimited" if continuous else f"{combos:,}")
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
    tuned = next(v for v in VARIANTS if v.family == family and v.version in ("Tuned", "Baseline"))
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