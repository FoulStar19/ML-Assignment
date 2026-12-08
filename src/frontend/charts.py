import altair as alt
import pandas as pd
import streamlit as st

from .config import STATUS_COLORS

STATUS_SCALE = alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))


def cards(items, cols=4):
    """Metric-style cards that wrap long text instead of truncating it (st.metric cuts long text with "...").

    items = [(label, value, subtext), ...] or [(label, value, subtext, tone), ...] where tone is "good" or "bad"
    (colours the subtext green / red). The .card styles are in dashboard.CSS. Lives here because both
    dashboard.py and comparison.py import this module (comparison.py cannot import dashboard.py: circular)."""
    html = ""
    for item in items:
        label, value, sub = item[:3]
        tone = item[3] if len(item) > 3 and item[3] else ""
        html += (f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div>'
                 f'<div class="sub {tone}">{sub}</div></div>')
    st.markdown(f'<div class="card-grid" style="--cols:{cols}">{html}</div>', unsafe_allow_html=True)


def status_bar(df, unit="Records"):
    counts = df["Status"].value_counts().reindex(list(STATUS_COLORS), fill_value=0).rename_axis("Status").reset_index(name="Rows")
    return (alt.Chart(counts).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Status:N", sort=list(STATUS_COLORS), title=None), x=alt.X("Rows:Q", title=unit),
                    color=alt.Color("Status:N", scale=STATUS_SCALE, legend=None), tooltip=["Status", "Rows"])
            .properties(height=150))


def status_share(df, field, unit="records"):
    """Share of Understocking / Overstocking / Sufficient for every value of `field` (Store_ID, category...).
    The group size is written in each label: a 100% bar looks the same for 5 items and for 5,000."""
    d = df.dropna(subset=[field])[[field, "Status"]].copy()
    counts = d[field].value_counts()
    d["Group"] = d[field].map(lambda v: f"{v} (n={counts[v]:,})")
    order = [f"{v} (n={c:,})" for v, c in counts.items()]
    return (alt.Chart(d).mark_bar()
            .encode(y=alt.Y("Group:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
                    x=alt.X("count():Q", stack="normalize", title=f"Share of {unit}", axis=alt.Axis(format="%")),
                    color=alt.Color("Status:N", scale=STATUS_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=[field, "Status", alt.Tooltip("count():Q", title=unit.capitalize())])
            .properties(height=max(160, 30 * len(counts) + 70)))


def status_by_category(df, unit="records"):
    return status_share(df, "Product_Category", unit)


def status_over_time(df):
    """Share of records per week split by status (long table: Date, Status, Rows; every week has a row for every status,
    0 where there were none, so the areas do not slope across gaps)."""
    return (alt.Chart(df).mark_area(opacity=0.85)
            .encode(x=alt.X("Date:T", title=None),
                    y=alt.Y("Rows:Q", stack="normalize", title="Share of records in the week", axis=alt.Axis(format="%")),
                    color=alt.Color("Status:N", scale=STATUS_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=[alt.Tooltip("Date:T", title="Week starting", format="%d %b %Y"), "Status", alt.Tooltip("Rows:Q", title="Records")])
            .properties(height=260))


def cover_histogram(df, rules, unit="Records"):
    """Days of cover. Very long covers (tiny predicted demand) would squeeze everything into one bar, so the axis stops at
    3 x the overstocking limit and the last bar holds everything above it."""
    cap = max(rules.overstock_days * 3, 1)
    d = pd.DataFrame({"Cover_Shown": df["Cover_Days"].clip(upper=cap - 1e-6)})
    n_cut = int((df["Cover_Days"] >= cap).sum())
    xt = f"Days of cover (stock / predicted daily units)" + (f"; {n_cut:,} above {cap} days are in the last bar" if n_cut else "")
    dom = alt.Scale(domain=[0, cap])
    hist = (alt.Chart(d).mark_bar(color="#6c8ebf", opacity=0.8)
            .encode(x=alt.X("Cover_Shown:Q", bin=alt.Bin(extent=[0, cap], step=cap / 40), scale=dom, title=xt),
                    y=alt.Y("count():Q", title=unit)))
    lim = pd.DataFrame({"Limit": [f"Understocking limit ({rules.understock_days} days)", f"Overstocking limit ({rules.overstock_days} days)"],
                        "days": [rules.understock_days, rules.overstock_days]})
    rules_ = (alt.Chart(lim).mark_rule(strokeDash=[5, 4], size=2)
              .encode(x=alt.X("days:Q", scale=dom),
                      color=alt.Color("Limit:N", scale=alt.Scale(domain=list(lim["Limit"]), range=["#d62728", "#ff7f0e"]),
                                      legend=alt.Legend(orient="bottom", title=None))))
    return (hist + rules_).properties(height=260)


def stock_vs_demand(inventory, pred, rules):
    d = pd.DataFrame({
        "Item": ["Stock on hand", f"Understocking line ({rules.understock_days} days)", f"Target stock ({rules.target_days} days)", f"Overstock line ({rules.overstock_days} days)"],
        "Units": [inventory, pred * rules.understock_days, pred * rules.target_days, pred * rules.overstock_days]})
    d["Units"] = d["Units"].round(0)
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Item:N", sort=None, title=None), x=alt.X("Units:Q"),
                    color=alt.condition(alt.datum.Item == "Stock on hand", alt.value("#1f77b4"), alt.value("#b0b7c3")),
                    tooltip=["Item", "Units"])
            .properties(height=180))


def what_if_line(df, xcol, xtitle):
    return (alt.Chart(df).mark_line(point=True, color="#1f77b4")
            .encode(x=alt.X(f"{xcol}:Q", title=xtitle), y=alt.Y("Predicted:Q", title="Predicted units", scale=alt.Scale(zero=True)),
                    tooltip=[xcol, alt.Tooltip("Predicted:Q", format=".1f")])
            .properties(height=200))


def actual_vs_predicted(actual, pred):
    d = pd.DataFrame({"Actual": actual, "Predicted": pred})
    top = float(max(d.max()))
    dom = alt.Scale(domain=[0, top])      # the same range on both axes, so the dashed line really is "predicted = actual"
    pts = alt.Chart(d).mark_circle(size=14, opacity=0.25).encode(x=alt.X("Actual:Q", title="Actual units sold", scale=dom), y=alt.Y("Predicted:Q", title="Predicted units sold", scale=dom))
    line = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color="#d62728", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
    return (pts + line).properties(height=300)


def residual_hist(actual, pred):
    d = pd.DataFrame({"Error": pred - actual})
    hist = (alt.Chart(d).mark_bar(color="#6c8ebf")
            .encode(x=alt.X("Error:Q", bin=alt.Bin(maxbins=40), title="Predicted - actual (units)"), y=alt.Y("count():Q", title="Records")))
    mean = float(d["Error"].mean())
    lines = pd.DataFrame({"x": [0.0, mean], "Line": ["No error", f"Mean error ({mean:+.2f})"]})
    rules_ = (alt.Chart(lines).mark_rule(size=2, strokeDash=[5, 4])
              .encode(x="x:Q", color=alt.Color("Line:N", scale=alt.Scale(domain=list(lines["Line"]), range=["#444444", "#d62728"]),
                                               legend=alt.Legend(orient="bottom", title=None))))
    return (hist + rules_).properties(height=300)


def bar_h(df, label, value, title, color="#6c8ebf", fmt=".3f", extra=()):
    """Horizontal bars; `extra` = more columns to show in the tooltip (for example the number of records)."""
    return (alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=4)
            .encode(y=alt.Y(f"{label}:N", sort="-x", title=None), x=alt.X(f"{value}:Q", title=title),
                    tooltip=[label, alt.Tooltip(f"{value}:Q", format=fmt)] + list(extra))
            .properties(height=max(120, 26 * len(df))))


def promo_cover_curve(options, rules):
    """Days of cover at each tested discount, with the target / overstock limits and the recommended point."""
    d = options.copy()
    d["Pick"] = d["Recommended"].map({True: "Recommended", False: "Other"})
    x = alt.X("Discount:Q", title="Discount %", axis=alt.Axis(values=list(d["Discount"])))
    y = alt.Y("Cover_Days:Q", title="Days of cover", scale=alt.Scale(zero=True))
    line = alt.Chart(d).mark_line(color="#9aa5b1").encode(x=x, y=y)
    pts = (alt.Chart(d).mark_circle(size=110)
           .encode(x=x, y=y,
                   color=alt.Color("Pick:N", scale=alt.Scale(domain=["Recommended", "Other"], range=["#2ca02c", "#9aa5b1"]), legend=None),
                   tooltip=["Discount", alt.Tooltip("Predicted_Units:Q", format=".1f"), alt.Tooltip("Cover_Days:Q", format=".1f")]))
    lim = pd.DataFrame({"Limit": [f"Target ({rules.target_days} days)", f"Overstock limit ({rules.overstock_days} days)"],
                        "days": [rules.target_days, rules.overstock_days]})
    rules_ = (alt.Chart(lim).mark_rule(strokeDash=[5, 4], size=2)
              .encode(y="days:Q", color=alt.Color("Limit:N", scale=alt.Scale(domain=list(lim["Limit"]), range=["#2ca02c", "#ff7f0e"]),
                                                  legend=alt.Legend(orient="bottom", title=None))))
    return (line + pts + rules_).properties(height=220)


def replenish_timeline(proj, limit_units, order_date, arrival_date, order_range=None, paths=None):
    """Expected stock with shaded likely ranges, a few simulated outcomes, the delivery jump, the understocking level and the order window.

    `proj` needs Date and Stock; Low / High (middle 80% of simulated runs) shade the wider range and Low50 / High50 (middle 50%)
    the inner one when present. `paths` = optional long table (Date, Path, Stock) of a few single runs, drawn thin so the
    day-to-day wobble shows. `order_range` = (earliest, latest) dates for placing the order; drawn as a band, not one exact line."""
    cut = pd.Timestamp(arrival_date)
    proj = proj.assign(Segment=proj["Date"] >= cut)                            # the delivery is a jump, so draw before / after separately
    x = alt.X("Date:T", title=None)
    y_title = "Units in stock"
    layers = []
    if "Low" in proj.columns:
        layers.append(alt.Chart(proj).mark_area(color="#1f77b4", opacity=0.14)
                      .encode(x=x, y=alt.Y("Low:Q", title=y_title), y2="High:Q", detail="Segment:N"))
    if "Low50" in proj.columns:
        layers.append(alt.Chart(proj).mark_area(color="#1f77b4", opacity=0.22)
                      .encode(x=x, y=alt.Y("Low50:Q", title=y_title), y2="High50:Q", detail="Segment:N"))
    if paths is not None and len(paths):
        p = paths.assign(Segment=paths["Date"] >= cut)
        layers.append(alt.Chart(p).mark_line(color="#5b6b7f", strokeWidth=1, opacity=0.6)
                      .encode(x=x, y=alt.Y("Stock:Q", title=y_title), detail=["Path:N", "Segment:N"]))
    layers.append(alt.Chart(proj).mark_line(color="#1f77b4", strokeWidth=2.5)
                  .encode(x=x, y=alt.Y("Stock:Q", title=y_title), detail="Segment:N",
                          tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("Stock:Q", title="Expected stock", format=".0f")]
                                  + ([alt.Tooltip("Low:Q", title="Likely low (80%)", format=".0f"), alt.Tooltip("High:Q", title="Likely high (80%)", format=".0f")]
                                     if "Low" in proj.columns else [])))
    legend_color = alt.Color("Line:N", scale=alt.Scale(domain=["Understocking level"], range=["#d62728"]),
                             legend=alt.Legend(orient="bottom", title=None))
    if "Limit" in proj.columns:       # day-by-day forecast: the level moves with the forecast demand
        layers.append(alt.Chart(proj.assign(Line="Understocking level")).mark_line(strokeDash=[5, 4], size=2)
                      .encode(x="Date:T", y="Limit:Q", color=legend_color))
    else:
        layers.append(alt.Chart(pd.DataFrame({"y": [limit_units], "Line": ["Understocking level"]}))
                      .mark_rule(strokeDash=[5, 4], size=2).encode(y="y:Q", color=legend_color))
    if order_range is not None and order_range[0] != order_range[1]:
        win = pd.DataFrame({"start": [pd.Timestamp(order_range[0])], "end": [pd.Timestamp(order_range[1]) + pd.Timedelta(days=1)],
                            "Window": ["Likely order window"]})
        layers.append(alt.Chart(win).mark_rect(opacity=0.25)
                      .encode(x="start:T", x2="end:T",
                              color=alt.Color("Window:N", scale=alt.Scale(domain=["Likely order window"], range=["#ff7f0e"]),
                                              legend=alt.Legend(orient="bottom", title=None))))
    events = pd.DataFrame({"Date": [pd.Timestamp(order_date), pd.Timestamp(arrival_date)], "Event": ["Expected order", "Expected delivery"]})
    layers.append(alt.Chart(events).mark_rule(size=2, strokeDash=[2, 3])
                  .encode(x="Date:T", color=alt.Color("Event:N", scale=alt.Scale(domain=["Expected order", "Expected delivery"], range=["#ff7f0e", "#2ca02c"]),
                                                      legend=alt.Legend(orient="bottom", title=None)),
                          tooltip=["Event", alt.Tooltip("Date:T", format="%d %b %Y")]))
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=240)



# ─────────────────────────────────────────────
# Model comparison tab (default vs tuned versions of every model)
# ─────────────────────────────────────────────
VERSION_SCALE = alt.Scale(domain=["Default", "Tuned", "Baseline"], range=["#9aa5b1", "#2a7ab0", "#e0a030"])
SERIES_SCALE = alt.Scale(domain=["Actual", "Predicted"], range=["#2ca02c", "#d62728"])


def _chart_height(n_rows):
    """Total chart height. Streamlit fits the chart (axis, title and legend included) into this height, so leave room
    for them on top of the rows, otherwise a chart with few rows is squashed."""
    return max(240, 38 * n_rows + 130)


def _variant_axis(order):
    return alt.Y("Variant:N", sort=order, title=None, axis=alt.Axis(labelLimit=240))


def metric_compare(df, metric, title, mode="min", fmt=".3f", height=None):
    """One bar per model variant for one metric. mode: "min" lower is better, "max" higher is better, "abs" closest to 0.
    The best bar gets a green outline; bars are coloured by Default / Tuned."""
    d = df[["Variant", "Version", metric]].reset_index(drop=True)
    key = d[metric].abs() if mode == "abs" else d[metric]
    best = key.idxmax() if mode == "max" else key.idxmin()
    d["Best"] = d.index == best
    ref = float(key.iloc[best])

    def _label(v, k):
        s = format(float(v), fmt)
        if k == key.iloc[best] or not ref:
            return s
        worse = (ref - float(k)) / abs(ref) * 100 if mode == "max" else (float(k) - ref) / abs(ref) * 100
        return s if abs(worse) < 0.05 else f"{s}  (+{worse:.1f}% worse)"
    d["Label"] = [_label(v, k) for v, k in zip(d[metric], key)]       # bars start at 0, so small gaps are invisible: say them in words
    order = list(d.assign(_k=key).sort_values("_k", ascending=(mode != "max"))["Variant"])
    base = alt.Chart(d).encode(y=_variant_axis(order))
    bars = (base.mark_bar(cornerRadiusEnd=4, stroke="#2ca02c")
            .encode(x=alt.X(f"{metric}:Q", title=title),
                    color=alt.Color("Version:N", scale=VERSION_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    strokeWidth=alt.condition("datum.Best", alt.value(3), alt.value(0)),
                    tooltip=["Variant", alt.Tooltip(f"{metric}:Q", format=fmt)]))
    pos = (base.mark_text(align="left", baseline="middle", dx=5, fontSize=11)
           .encode(x=alt.X(f"{metric}:Q"), text="Label:N").transform_filter(f"datum['{metric}'] >= 0"))
    neg = (base.mark_text(align="right", baseline="middle", dx=-5, fontSize=11)        # a negative bar (Bias) grows to the left
           .encode(x=alt.X(f"{metric}:Q"), text="Label:N").transform_filter(f"datum['{metric}'] < 0"))
    return (bars + pos + neg).properties(height=height or _chart_height(len(d)))


def train_vs_test_r2(df, height=None):
    """Train and test R² of every variant joined by a line: a long line = overfitting."""
    d = df[["Variant", "Train R²", "R²"]].rename(columns={"Train R²": "Train", "R²": "Test"})
    order = list(d.sort_values("Test", ascending=False)["Variant"])
    x_title = "R² (train vs test)"
    link = (alt.Chart(d).mark_rule(color="#b0b7c3", size=3)
            .encode(y=_variant_axis(order), x=alt.X("Test:Q", title=x_title, scale=alt.Scale(zero=False)), x2="Train:Q"))
    long = d.melt("Variant", var_name="Split", value_name="R2")
    pts = (alt.Chart(long).mark_circle(size=130, opacity=1)
           .encode(y=_variant_axis(order), x=alt.X("R2:Q", title=x_title, scale=alt.Scale(zero=False)),
                   color=alt.Color("Split:N", scale=alt.Scale(domain=["Train", "Test"], range=["#d62728", "#1f77b4"]),
                                   legend=alt.Legend(orient="bottom", title=None)),
                   tooltip=["Variant", "Split", alt.Tooltip("R2:Q", format=".3f", title="R²")]))
    return (link + pts).properties(height=height or _chart_height(len(d)))


def tuning_effect(df, height=None):
    """Change in test RMSE (%) after tuning, one bar per model (green = tuning helped, grey = within the noise of the cross-validation)."""
    d = df.copy()
    d["Pos"] = d["Change"].clip(lower=0)
    y = alt.Y("Model:N", sort="x", title=None)
    bars = (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(y=y, x=alt.X("Change:Q", title="Change in test RMSE after tuning (%)"),
                    color=(alt.Color("Verdict:N", scale=alt.Scale(domain=["Better", "Worse", "Within noise"], range=["#2ca02c", "#d62728", "#b0b7c0"]),
                                  legend=alt.Legend(orient="bottom", title=None)) if "Verdict" in d.columns
                           else alt.condition("datum.Change < 0", alt.value("#2ca02c"), alt.value("#d62728"))),
                    tooltip=["Model", alt.Tooltip("Default RMSE:Q", format=".3f"), alt.Tooltip("Tuned RMSE:Q", format=".3f"),
                             alt.Tooltip("Change:Q", format="+.1f")]))
    labels = (alt.Chart(d).mark_text(align="left", baseline="middle", dx=5, fontSize=11)
              .encode(y=y, x=alt.X("Pos:Q", title=None), text=alt.Text("Change:Q", format="+.1f")))
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#444").encode(x="x:Q")
    return (bars + labels + zero).properties(height=height or _chart_height(len(d)))


def baseline_change(df, height=None):
    """Change in test RMSE (%) of every model vs the Linear Regression baseline (green = better, red = worse, grey = within the noise)."""
    d = df.copy()
    d["Pos"] = d["Change"].clip(lower=0)
    y = alt.Y("Variant:N", sort="x", title=None, axis=alt.Axis(labelLimit=240))
    bars = (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(y=y, x=alt.X("Change:Q", title="Change in test RMSE vs the baseline (%)"),
                    color=(alt.Color("Verdict:N", scale=alt.Scale(domain=["Better", "Worse", "Within noise"], range=["#2ca02c", "#d62728", "#b0b7c0"]),
                                  legend=alt.Legend(orient="bottom", title=None)) if "Verdict" in d.columns
                           else alt.condition("datum.Change < 0", alt.value("#2ca02c"), alt.value("#d62728"))),
                    tooltip=["Variant", alt.Tooltip("Baseline RMSE:Q", format=".3f"), alt.Tooltip("RMSE:Q", format=".3f"),
                             alt.Tooltip("Change:Q", format="+.1f")]))
    labels = (alt.Chart(d).mark_text(align="left", baseline="middle", dx=5, fontSize=11)
              .encode(y=y, x=alt.X("Pos:Q", title=None), text=alt.Text("Change:Q", format="+.1f")))
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#444").encode(x="x:Q")
    return (bars + labels + zero).properties(height=height or _chart_height(len(d)))


def rank_heatmap(long, variant_order, metric_order, height=None):
    """Rank (1 = best) of every variant on every metric."""
    n = max(int(long["Rank"].max()), 2)
    base = alt.Chart(long).encode(
        x=alt.X("Metric:N", sort=metric_order, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("Variant:N", sort=variant_order, title=None, axis=alt.Axis(labelLimit=240)))
    rect = base.mark_rect().encode(
        color=alt.Color("Rank:Q", scale=alt.Scale(scheme="redyellowgreen", reverse=True, domain=[1, n]), legend=None),
        tooltip=["Variant", "Metric", "Rank", alt.Tooltip("Value:Q", format=".3f")])
    text = base.mark_text(fontSize=12).encode(text=alt.Text("Rank:Q", format="d"), color=alt.value("black"))
    return (rect + text).properties(height=height or _chart_height(len(variant_order)))


def residual_scatter(pred, resid):
    d = pd.DataFrame({"Predicted": pred, "Residual": resid})
    pts = (alt.Chart(d).mark_circle(size=14, opacity=0.25)
           .encode(x=alt.X("Predicted:Q", title="Predicted units sold"), y=alt.Y("Residual:Q", title="Predicted - actual (units)")))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#d62728", strokeDash=[5, 4]).encode(y="y:Q")
    return (pts + zero).properties(height=300)


def calibration(df):
    """Average actual vs predicted units for 10 equal-sized groups of records, from lowest to highest PREDICTED sales.
    (Grouping by actual sales would always make the predicted line look flatter, even for a well calibrated model.)"""
    return (alt.Chart(df).mark_line(point=True)
            .encode(x=alt.X("Decile:O", title="Predicted sales group (1 = lowest, 10 = highest)", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Units:Q", title="Average units sold"),
                    color=alt.Color("Series:N", scale=SERIES_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Decile", "Series", alt.Tooltip("Units:Q", format=".1f")])
            .properties(height=300))


def daily_trend(df):
    """Average actual vs predicted units per day over the test period (long table: Date, Series, Units)."""
    return (alt.Chart(df).mark_line()
            .encode(x=alt.X("Date:T", title=None),
                    y=alt.Y("Units:Q", title="Average units sold per record", scale=alt.Scale(zero=False)),
                    color=alt.Color("Series:N", scale=SERIES_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series", alt.Tooltip("Units:Q", format=".1f")])
            .properties(height=260))


def monthly_error(df):
    """WAPE (error as % of sales) per calendar month of the test period (table: Month as text, WAPE, MAE, Records, Days).
    Months with fewer than 25 days of data (the first and last of the period) are drawn lighter."""
    return (alt.Chart(df).mark_bar(cornerRadiusEnd=4)
            .encode(x=alt.X("Month:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
                    y=alt.Y("WAPE:Q", title="WAPE (% of sales)"),
                    color=alt.condition("datum.Days < 25", alt.value("#c5d0e6"), alt.value("#6c8ebf")),
                    tooltip=["Month", alt.Tooltip("WAPE:Q", format=".1f"), alt.Tooltip("MAE:Q", format=".2f"), "Records", "Days"])
            .properties(height=240))