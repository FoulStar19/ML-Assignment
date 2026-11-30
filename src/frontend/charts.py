import altair as alt
import pandas as pd

from .config import STATUS_COLORS

STATUS_SCALE = alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))


def status_bar(df):
    counts = df["Status"].value_counts().reindex(list(STATUS_COLORS), fill_value=0).rename_axis("Status").reset_index(name="Rows")
    return (alt.Chart(counts).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Status:N", sort=list(STATUS_COLORS), title=None), x=alt.X("Rows:Q", title="Records"),
                    color=alt.Color("Status:N", scale=STATUS_SCALE, legend=None), tooltip=["Status", "Rows"])
            .properties(height=150))


def status_by_category(df):
    return (alt.Chart(df).mark_bar()
            .encode(y=alt.Y("Product_Category:N", title=None), x=alt.X("count():Q", stack="normalize", title="Share of records", axis=alt.Axis(format="%")),
                    color=alt.Color("Status:N", scale=STATUS_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Product_Category", "Status", "count()"])
            .properties(height=260))


def cover_histogram(df, rules):
    rule_df = pd.DataFrame({"days": [rules.understock_days, rules.overstock_days]})
    hist = (alt.Chart(df).mark_bar(color="#6c8ebf", opacity=0.8)
            .encode(x=alt.X("Cover_Days:Q", bin=alt.Bin(maxbins=40), title="Days of cover (stock / predicted daily units)"),
                    y=alt.Y("count():Q", title="Records")))
    rules_ = alt.Chart(rule_df).mark_rule(strokeDash=[5, 4], size=2, color="#444").encode(x="days:Q")
    return (hist + rules_).properties(height=260)


def stock_vs_demand(inventory, pred, rules):
    d = pd.DataFrame({
        "Item": ["Stock on hand", f"Demand ({rules.understock_days} days)", f"Target stock ({rules.target_days} days)", f"Overstock line ({rules.overstock_days} days)"],
        "Units": [inventory, pred * rules.understock_days, pred * rules.target_days, pred * rules.overstock_days]})
    d["Units"] = d["Units"].round(0)
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Item:N", sort=None, title=None), x=alt.X("Units:Q"),
                    color=alt.condition(alt.datum.Item == "Stock on hand", alt.value("#1f77b4"), alt.value("#b0b7c3")),
                    tooltip=["Item", "Units"])
            .properties(height=180))


def what_if_line(df, xcol, xtitle):
    return (alt.Chart(df).mark_line(point=True, color="#1f77b4")
            .encode(x=alt.X(f"{xcol}:Q", title=xtitle), y=alt.Y("Predicted:Q", title="Predicted units", scale=alt.Scale(zero=False)),
                    tooltip=[xcol, alt.Tooltip("Predicted:Q", format=".1f")])
            .properties(height=200))


def metric_bars(df, metric, title, lower_better=True):
    d = df.reset_index().rename(columns={"index": "Model"})
    best = d[metric].idxmin() if lower_better else d[metric].idxmax()
    d["Best"] = d.index == best
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Model:N", sort=None, title=None), x=alt.X(f"{metric}:Q", title=title),
                    color=alt.condition("datum.Best", alt.value("#2ca02c"), alt.value("#9aa5b1")),
                    tooltip=["Model", alt.Tooltip(f"{metric}:Q", format=".3f")])
            .properties(height=160))


def actual_vs_predicted(actual, pred):
    d = pd.DataFrame({"Actual": actual, "Predicted": pred})
    top = float(max(d.max()))
    pts = alt.Chart(d).mark_circle(size=14, opacity=0.25).encode(x=alt.X("Actual:Q", title="Actual units sold"), y=alt.Y("Predicted:Q", title="Predicted units sold"))
    line = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color="#d62728", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
    return (pts + line).properties(height=300)


def residual_hist(actual, pred):
    d = pd.DataFrame({"Error": pred - actual})
    return (alt.Chart(d).mark_bar(color="#6c8ebf")
            .encode(x=alt.X("Error:Q", bin=alt.Bin(maxbins=40), title="Predicted - actual (units)"), y=alt.Y("count():Q", title="Records"))
            .properties(height=300))


def bar_h(df, label, value, title, color="#6c8ebf"):
    return (alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=4)
            .encode(y=alt.Y(f"{label}:N", sort="-x", title=None), x=alt.X(f"{value}:Q", title=title),
                    tooltip=[label, alt.Tooltip(f"{value}:Q", format=".3f")])
            .properties(height=max(120, 26 * len(df))))


def promo_cover_curve(options, rules):
    """Days of cover at each tested discount, with the target / overstock limits and the recommended point."""
    d = options.copy()
    d["Pick"] = d["Recommended"].map({True: "Recommended", False: "Other"})
    x = alt.X("Discount:Q", title="Discount %", axis=alt.Axis(values=list(d["Discount"])))
    y = alt.Y("Cover_Days:Q", title="Days of cover", scale=alt.Scale(zero=False))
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


def replenish_timeline(proj, limit_units, order_date, arrival_date):
    """Expected stock over time (with the delivery), the understocking level and the order / arrival dates."""
    line = (alt.Chart(proj).mark_line(color="#1f77b4", interpolate="step-after")
            .encode(x=alt.X("Date:T", title=None), y=alt.Y("Stock:Q", title="Units in stock"),
                    tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("Stock:Q", format=".0f")]))
    limit = (alt.Chart(pd.DataFrame({"y": [limit_units], "Line": ["Understocking level"]}))
             .mark_rule(strokeDash=[5, 4], size=2)
             .encode(y="y:Q", color=alt.Color("Line:N", scale=alt.Scale(domain=["Understocking level"], range=["#d62728"]),
                                              legend=alt.Legend(orient="bottom", title=None))))
    events = pd.DataFrame({"Date": [pd.Timestamp(order_date), pd.Timestamp(arrival_date)], "Event": ["Place order", "Delivery arrives"]})
    marks = (alt.Chart(events).mark_rule(size=2)
             .encode(x="Date:T", color=alt.Color("Event:N", scale=alt.Scale(domain=["Place order", "Delivery arrives"], range=["#ff7f0e", "#2ca02c"]),
                                                 legend=alt.Legend(orient="bottom", title=None)),
                     tooltip=["Event", alt.Tooltip("Date:T", format="%d %b %Y")]))
    return (line + limit + marks).resolve_scale(color="independent").properties(height=220)

