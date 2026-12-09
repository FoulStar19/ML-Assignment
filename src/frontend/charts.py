import altair as alt
import numpy as np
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
    return (alt.Chart(df).mark_area(opacity=0.85, interpolate="monotone")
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
    """Stock on hand against the three stock levels that follow from the predicted daily demand.
    The stock bar is coloured by its status, so the picture says "too little / too much / fine" without reading the numbers."""
    cover = inventory / max(float(pred), 0.5)
    status = "Understocking" if cover < rules.understock_days else "Overstocking" if cover > rules.overstock_days else "Sufficient stock"
    d = pd.DataFrame({
        "Item": ["Stock on hand", f"Understocking line ({rules.understock_days} days of demand)",
                 f"Target ({rules.target_days} days of demand)", f"Overstocking line ({rules.overstock_days} days of demand)"],
        "Units": [inventory, pred * rules.understock_days, pred * rules.target_days, pred * rules.overstock_days]})
    d["Units"] = d["Units"].round(0)
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=4)
            .encode(y=alt.Y("Item:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)), x=alt.X("Units:Q", title="Units"),
                    color=alt.condition(alt.datum.Item == "Stock on hand", alt.value(STATUS_COLORS[status]), alt.value("#b0b7c3")),
                    tooltip=["Item", "Units"])
            .properties(height=180))



def what_if_line(df, xcol, xtitle, current=None):
    """Predicted units at each tested value of one input (for example the discount).

    The model's answers at the tested values are the dots; they are joined by a smooth curve that keeps the shape of the answers
    (no straight segments and no overshoot), because the effect of a discount is not a straight line. `current` = the value the
    scenario uses now, ringed so the reader can find "today" on the curve."""
    x = alt.X(f"{xcol}:Q", title=xtitle, axis=alt.Axis(values=list(df[xcol])))
    y = alt.Y("Predicted:Q", title="Predicted units per day", scale=alt.Scale(zero=True))
    tip = [alt.Tooltip(f"{xcol}:Q", title=xtitle), alt.Tooltip("Predicted:Q", title="Predicted units", format=".1f")]
    line = alt.Chart(df).mark_line(color="#1f77b4", strokeWidth=3, interpolate="monotone").encode(x=x, y=y)
    pts = alt.Chart(df).mark_circle(color="#1f77b4", size=70).encode(x=x, y=y, tooltip=tip)
    layers = [line, pts]
    if current is not None and (df[xcol] == current).any():
        now = df[df[xcol] == current].assign(Point="Current scenario")
        layers.append(alt.Chart(now).mark_point(size=260, strokeWidth=3, filled=False)
                      .encode(x=x, y=y, color=alt.Color("Point:N", scale=alt.Scale(domain=["Current scenario"], range=["#ff7f0e"]),
                                                        legend=alt.Legend(orient="bottom", title=None)), tooltip=tip))
    return alt.layer(*layers).properties(height=220)



def actual_vs_predicted(actual, pred):
    d = pd.DataFrame({"Actual": np.asarray(actual, dtype=float), "Predicted": np.asarray(pred, dtype=float)})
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
    line = alt.Chart(d).mark_line(color="#9aa5b1", strokeWidth=3, interpolate="monotone").encode(x=x, y=y)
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


def demand_forecast(dates, units, order_date, arrival_date, actual=None):
    """Forecast units per day over the whole plan, on a zoomed axis (it does not start at 0), so the real ups and downs of
    the demand forecast are visible. The stock line above is a running total of this, so it only bends where this line moves.
    `actual` = optional Series (same dates) of real average units sold, drawn as a second line for comparison."""
    dates = pd.to_datetime(list(dates))
    d = pd.DataFrame({"Date": dates, "Units": np.asarray(units, dtype=float), "Series": "Predicted"})
    names = ["Predicted", "Actual (28-day average)", "Order", "Delivery"]
    colors = ["#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c"]
    if actual is not None and actual.notna().any():
        a = pd.DataFrame({"Date": dates, "Units": actual.to_numpy(dtype=float), "Series": "Actual (28-day average)"}).dropna()
        d = pd.concat([d, a], ignore_index=True)
    lo, hi = float(d["Units"].min()), float(d["Units"].max())
    pad = max((hi - lo) * 0.15, 0.5)
    scale = alt.Scale(domain=names, range=colors)
    line = (alt.Chart(d).mark_line(strokeWidth=2.5)
            .encode(x=alt.X("Date:T", title=None),
                    y=alt.Y("Units:Q", title="Units per day", scale=alt.Scale(domain=[max(lo - pad, 0), hi + pad], nice=True)),
                    color=alt.Color("Series:N", scale=scale, legend=None),
                    tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series", alt.Tooltip("Units:Q", format=".1f")]))
    events = pd.DataFrame({"Date": [pd.Timestamp(order_date), pd.Timestamp(arrival_date)], "Series": ["Order", "Delivery"]})
    marks = (alt.Chart(events).mark_rule(size=2, strokeDash=[2, 3])
             .encode(x="Date:T", color=alt.Color("Series:N", scale=scale, legend=alt.Legend(orient="bottom", title=None))))
    return alt.layer(line, marks).resolve_scale(color="independent").properties(height=170)


def _day(ts):
    """A calendar day as a Vega-Lite date (for an explicit time-axis range)."""
    ts = pd.Timestamp(ts)
    return alt.DateTime(year=ts.year, month=ts.month, date=ts.day)


def replenish_timeline(proj, order_date, arrival_date, window=None, unit="Units", target=None, paths=None):
    """Stock over time as a fan chart (no random runs: `proj` comes from recommender.stock_fan).

    The solid line is the expected stock if sales follow the forecast. The bands show where stock is likely to be once the ups and
    downs of real sales are added: the dark band holds about half of the outcomes (Low50 / High50 of `proj`), the light band about
    80% (Low / High), and both widen with time. `window` = (earliest, latest) day to place the order: an orange strip, with the central
    order date as a dashed line. The green dashed line is the delivery, the red line the reorder floor (`Limit`). With
    unit="Days of cover" the columns hold days of forecast demand instead of units, and `target` draws the target cover.
    `paths` (optional) = a few simulated runs (Date, Path, Stock, Segment; from recommender.simulate_stock) drawn as thin lines
    behind the expected line, to show how jagged real stock is day to day.
    Stock is broken at the delivery, which adds a block of stock at once. Events are labelled on the chart, so there is no legend."""
    cut = pd.Timestamp(arrival_date)
    order_ts = pd.Timestamp(order_date)
    first, last = proj["Date"].min(), proj["Date"].max()
    if "Segment" not in proj.columns:
        proj = proj.assign(Segment=proj["Date"] >= cut)
    BLUE, NAVY, RED, ORANGE, GREEN, GREY = "#1f77b4", "#1f3b5c", "#d62728", "#ff7f0e", "#2ca02c", "#7f7f7f"
    HEIGHT = 280
    cover = unit == "Days of cover"
    ytitle, fmt = ("Days of cover", ".1f") if cover else ("Units in stock", ".0f")
    cols = [c for c in ("Stock", "High", "Limit") if c in proj.columns]
    data_top = float(proj[cols].to_numpy().max())
    if paths is not None and len(paths):
        data_top = max(data_top, float(paths["Stock"].max()))
    top = data_top * 1.22                                   # head room for the two label rows above the data
    rule_top = data_top * 1.04

    xs = alt.Scale(domain=[_day(first), _day(last)])
    ys = alt.Scale(domain=[0, top], nice=False)
    x = alt.X("Date:T", title=None, scale=xs, axis=alt.Axis(grid=False, format="%d %b"))
    def y(field):
        return alt.Y(f"{field}:Q", title=ytitle, scale=ys, axis=alt.Axis(minExtent=55))
    layers = []

    # Order window: a very faint tint behind everything plus a solid bar along the bottom edge (both in chart units, so the bar
    # always sits on the 0 line). A single day -> just the dashed order line below.
    has_window = window is not None and pd.Timestamp(window[0]) != pd.Timestamp(window[1])
    if has_window:
        w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1]) + pd.Timedelta(days=1)
        strip = pd.DataFrame({"Start": [w0], "End": [w1], "Y0": [0.0], "Y1": [data_top * 0.04]})
        sx = alt.X("Start:T", title=None, scale=xs)
        layers.append(alt.Chart(strip).mark_rect(color=ORANGE, opacity=0.08, clip=True).encode(x=sx, x2="End:T"))
        layers.append(alt.Chart(strip).mark_rect(color=ORANGE, opacity=0.6, clip=True).encode(x=sx, x2="End:T", y=y("Y0"), y2="Y1:Q"))

    # Fan: light 80% band, then the darker 50% band on top
    if "Low" in proj.columns:
        layers.append(alt.Chart(proj).mark_area(color=BLUE, opacity=0.14, interpolate="linear")
                      .encode(x=x, y=y("Low"), y2="High:Q", detail="Segment:N"))
    if "Low50" in proj.columns:
        layers.append(alt.Chart(proj).mark_area(color=BLUE, opacity=0.28, interpolate="linear")
                      .encode(x=x, y=y("Low50"), y2="High50:Q", detail="Segment:N"))

    # Reorder floor (red), labelled on the left where the space under it is empty
    layers.append(alt.Chart(proj).mark_line(color=RED, size=2, interpolate="linear").encode(x=x, y=y("Limit")))
    layers.append(alt.Chart(proj.head(1)).mark_text(color=RED, align="left", baseline="top", dx=4, dy=6, fontSize=11)
                  .encode(x=x, y=y("Limit"), text=alt.value("Reorder floor")))
    if target is not None:                                  # days-of-cover view: the level the order restores
        tgt = pd.DataFrame({"Date": [first], "Target": [float(target)]})
        layers.append(alt.Chart(tgt).mark_rule(color=GREY, size=1.5, strokeDash=[2, 3]).encode(y=y("Target")))
        layers.append(alt.Chart(tgt).mark_text(color=GREY, align="left", baseline="bottom", dx=4, dy=-4, fontSize=11)
                      .encode(x=x, y=y("Target"), text=alt.value("Target cover")))

    # A few simulated runs: thin lines behind the expected stock
    if paths is not None and len(paths):
        layers.append(alt.Chart(paths).mark_line(color=BLUE, opacity=0.5, strokeWidth=1, interpolate="linear", clip=True)
                      .encode(x=x, y=y("Stock"), detail=["Path:N", "Segment:N"]))

    # Expected stock
    layers.append(alt.Chart(proj).mark_line(color=NAVY, strokeWidth=2.5, interpolate="linear").encode(x=x, y=y("Stock"), detail="Segment:N"))

    # Order and delivery lines (they stop below the label rows), labelled on the chart
    for when, color in ((order_ts, ORANGE), (cut, GREEN)):
        line = pd.DataFrame({"Date": [when], "Y0": [0.0], "Y1": [rule_top]})
        layers.append(alt.Chart(line).mark_rule(color=color, size=2, strokeDash=[4, 3]).encode(x=x, y=y("Y0"), y2="Y1:Q"))
    if has_window:
        label_x, label, align, dx = w0 + (w1 - w0) / 2, "Order window", "center", 0
    elif order_ts <= first:                                 # no room to the left of the first day: put the label to the right
        label_x, label, align, dx = order_ts, "Order today", "left", 4
    else:
        label_x, label, align, dx = order_ts, "Order", "right", -4
    layers.append(alt.Chart(pd.DataFrame({"Date": [label_x], "Text": [label]}))
                  .mark_text(color=ORANGE, align=align, dx=dx, baseline="top", fontSize=11, fontWeight="bold")
                  .encode(x=x, y=alt.value(4), text="Text:N"))
    layers.append(alt.Chart(pd.DataFrame({"Date": [cut], "Text": ["Delivery"]}))
                  .mark_text(color=GREEN, align="left", dx=4, baseline="top", fontSize=11, fontWeight="bold")
                  .encode(x=x, y=alt.value(20), text="Text:N"))

    # Invisible points on the expected line so hovering any day shows the numbers behind the bands
    what = "Expected cover (days)" if cover else "Expected stock"
    tip = [alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("Stock:Q", title=what, format=fmt)]
    hover = alt.Chart(proj)
    if "Low50" in proj.columns:
        hover = hover.transform_calculate(R50=f'format(datum.Low50, "{fmt}") + " to " + format(datum.High50, "{fmt}")',
                                          R80=f'format(datum.Low, "{fmt}") + " to " + format(datum.High, "{fmt}")')
        tip += [alt.Tooltip("R50:N", title="Likely range (50%)"), alt.Tooltip("R80:N", title="Likely range (80%)")]
    layers.append(hover.mark_circle(opacity=0, size=220).encode(x=x, y=y("Stock"), tooltip=tip))

    return alt.layer(*layers).properties(height=HEIGHT)


def stockout_strip(proj, arrival_date):
    """Small chart under the stock chart, same dates: the chance that stock is at 0 on each day (`Empty` from recommender.stock_fan).
    Always drawn on a 0-100% scale, so a flat line near 0 honestly means there is almost no risk."""
    cut = pd.Timestamp(arrival_date)
    first, last = proj["Date"].min(), proj["Date"].max()
    d = proj if "Segment" in proj.columns else proj.assign(Segment=proj["Date"] >= cut)
    RED, GREEN = "#d62728", "#2ca02c"
    xs = alt.Scale(domain=[_day(first), _day(last)])
    x = alt.X("Date:T", title=None, scale=xs, axis=alt.Axis(grid=False, format="%d %b"))
    y = alt.Y("Empty:Q", title="Chance empty", scale=alt.Scale(domain=[0, 1], nice=False),
              axis=alt.Axis(format="%", values=[0, 0.5, 1], minExtent=55))
    area = alt.Chart(d).mark_area(color=RED, opacity=0.3, line={"color": RED, "strokeWidth": 1.5}, interpolate="linear") \
        .encode(x=x, y=y, detail="Segment:N")
    rule = alt.Chart(pd.DataFrame({"Date": [cut]})).mark_rule(color=GREEN, size=2, strokeDash=[4, 3]).encode(x=x)
    hover = alt.Chart(d).mark_circle(opacity=0, size=220) \
        .encode(x=x, y=y, tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("Empty:Q", title="Chance stock is empty", format=".1%")])
    return alt.layer(area, rule, hover).properties(height=70)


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
    """Error against the predicted level, with a smoothed average of the error (the curve).
    A curve that stays on 0 means the model is equally accurate at low and high demand; a bend shows where it is off."""
    d = pd.DataFrame({"Predicted": np.asarray(pred, dtype=float), "Residual": np.asarray(resid, dtype=float)})
    pts = (alt.Chart(d).mark_circle(size=14, opacity=0.2, color="#6c8ebf")
           .encode(x=alt.X("Predicted:Q", title="Predicted units sold"), y=alt.Y("Residual:Q", title="Predicted - actual (units)")))
    zero = (alt.Chart(pd.DataFrame({"y": [0], "Line": "No error"})).mark_rule(strokeDash=[5, 4], size=1.5)
            .encode(y="y:Q", color=alt.Color("Line:N", scale=alt.Scale(domain=["No error", "Average error at this level"], range=["#444444", "#d62728"]),
                                             legend=alt.Legend(orient="bottom", title=None))))
    curve = (alt.Chart(d.assign(Line="Average error at this level"))
             .transform_loess("Predicted", "Residual", groupby=["Line"], bandwidth=0.35)
             .mark_line(strokeWidth=3)
             .encode(x="Predicted:Q", y="Residual:Q",
                     color=alt.Color("Line:N", scale=alt.Scale(domain=["No error", "Average error at this level"], range=["#444444", "#d62728"]), legend=None)))
    return (pts + zero + curve).resolve_scale(color="independent").properties(height=300)


def calibration(df):
    """Average actual vs predicted units for 10 equal-sized groups of records, from lowest to highest PREDICTED sales.
    (Grouping by actual sales would always make the predicted line look flatter, even for a well calibrated model.)"""
    return (alt.Chart(df).mark_line(point=True, strokeWidth=3, interpolate="monotone")
            .encode(x=alt.X("Decile:O", title="Predicted sales group (1 = lowest, 10 = highest)", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Units:Q", title="Average units sold"),
                    color=alt.Color("Series:N", scale=SERIES_SCALE, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Decile", "Series", alt.Tooltip("Units:Q", format=".1f")])
            .properties(height=300))


def daily_trend(df):
    """Average actual vs predicted units per day over the test period (long table: Date, Series, Units)."""
    return (alt.Chart(df).mark_line()
            .encode(x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %Y", tickCount="month", labelAngle=-45)),   # "Nov 2025", not a bare "2026" at January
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