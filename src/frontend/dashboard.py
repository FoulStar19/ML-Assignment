"""SmartStock AI dashboard. Call run() from app.py.

Tabs: Inventory Overview | Predict & Recommend | Model Comparison
Sidebar: forecast model, inventory rules, date window.
"""
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from . import charts, data, predictor, recommender as rec, results
from .comparison import comparison_tab
from .charts import cards
from .config import (MODELS, TEST_FILE, DATE_COL, HIGH_DEMAND_PCT, OVERSTOCK_DAYS, STATUS_COLORS, STATUS_ICONS, TARGET,
                     TARGET_DAYS, UNDERSTOCK_DAYS)
from model.evaluation import evaluate_model     # same metric code as the training scripts (config puts the project root on sys.path)

try:                                   # newer Streamlit uses width="stretch"; older versions use use_container_width
    import inspect
    STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.altair_chart).parameters else {"use_container_width": True}
except Exception:
    STRETCH = {"use_container_width": True}

try:                                   # bottom-align widgets of different heights where Streamlit supports it
    BOTTOM = {"vertical_alignment": "bottom"} if "vertical_alignment" in inspect.signature(st.columns).parameters else {}
except Exception:
    BOTTOM = {}

CSS = """
<style>
.block-container {padding-top: 2rem;}
div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); border-radius: 10px; padding: 8px 12px;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
/* Cards that wrap long text instead of truncating it */
.card-grid {display: grid; grid-template-columns: repeat(var(--cols, 4), minmax(0, 1fr)); gap: 0.75rem; margin-bottom: 1rem;}
@media (max-width: 900px) {.card-grid {grid-template-columns: repeat(2, minmax(0, 1fr));}}
.card {background: rgba(128,128,128,0.08); border-radius: 10px; padding: 8px 12px;}
.card .lbl {font-size: 0.85rem; opacity: 0.75;}
.card .val {font-size: 1.25rem; line-height: 1.3; overflow-wrap: anywhere;}
.card .sub {font-size: 0.8rem; opacity: 0.7; overflow-wrap: anywhere;}
.card .sub.good {color: #2ca02c; opacity: 1;}
.card .sub.bad {color: #d62728; opacity: 1;}
/* Predict & recommend: the scenario form stays on screen while you read the results */
div[data-testid="stColumn"]:has(.sticky-form) {position: sticky; top: 3.5rem; align-self: flex-start; max-height: calc(100vh - 4.5rem); overflow-y: auto;}
div[data-testid="column"]:has(.sticky-form) {position: sticky; top: 3.5rem; align-self: flex-start; max-height: calc(100vh - 4.5rem); overflow-y: auto;}
</style>
"""


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
def sidebar(models, y_all, test_dates):
    st.sidebar.title("📦 SmartStock AI")
    st.sidebar.caption("Demand forecasting and inventory recommendations")

    st.sidebar.subheader("Forecast model")
    scores = st.session_state.get("rmse_by_model", {})
    best = min(scores, key=scores.get) if scores else models[0].name
    names = [m.name for m in models]
    pick = st.sidebar.selectbox("Model", names, index=names.index(best),
                                format_func=lambda n: f"{n} (best RMSE)" if n == best and len(names) > 1 else n)
    spec = next(m for m in models if m.name == pick)

    st.sidebar.subheader("Inventory rules")
    under = st.sidebar.slider("Understocking if cover is below (days)", 3, 30, UNDERSTOCK_DAYS)
    over = st.sidebar.slider("Overstocking if cover is above (days)", under + 5, 120, max(OVERSTOCK_DAYS, under + 5))
    target = st.sidebar.slider("Replenish / trim to (days of cover)", under, over, min(max(TARGET_DAYS, under), over))
    pct = st.sidebar.slider("High demand = top percentile of past sales", 50, 99, HIGH_DEMAND_PCT)
    rules = rec.Rules(under, over, target, rec.high_demand_threshold(y_all, pct))
    st.sidebar.caption(f"Days of cover = stock ÷ predicted daily units. High demand = at least {rules.high_demand_units:.0f} units.")

    st.sidebar.subheader("Overview period")
    lo, hi = test_dates.min().date(), test_dates.max().date()
    default_lo = max(lo, hi - dt.timedelta(days=29))
    period = st.sidebar.date_input("Dates (test period)", (default_lo, hi), min_value=lo, max_value=hi)
    if not (isinstance(period, tuple) and len(period) == 2):
        period = (default_lo, hi)
    return spec, rules, period


# ─────────────────────────────────────────────
# Tab 1: Inventory overview
# ─────────────────────────────────────────────
def _at_discount(values, d):
    """The same scenario at another discount. A discount means a promotion is running; the Promotion toggle keeps it on even
    at 0%. The headline number, the what-if line and the promotion panel all use this one rule, so their points agree."""
    return {**values, "discount": d, "promotion": bool(values["promo_toggle"]) or d > 0}


ITEM_KEY = ["Store_ID", "Product_ID", "Product_Category", "Product_Subcategory"]


def _box():
    try:
        return st.container(border=True)
    except TypeError:                       # older Streamlit without bordered containers
        return st.container()


def _group_table(table, field):
    """One row per store / category / subcategory: how many records are in each status and how many units to move."""
    flags = table.assign(_u=table["Status"] == rec.UNDER, _o=table["Status"] == rec.OVER)
    out = flags.groupby(field).agg(Records=("Status", "size"), Understocking=("_u", "sum"), Overstocking=("_o", "sum"),
                                   Median_cover=("Cover_Days", "median"), To_replenish=("Order_Qty", "sum"),
                                   Excess=("Excess_Units", "sum")).reset_index()
    out["Sufficient"] = out["Records"] - out["Understocking"] - out["Overstocking"]
    out["Median_cover"] = out["Median_cover"].round(1)
    out = out.sort_values(["Understocking", "Overstocking"], ascending=False)
    return out[[field, "Records", "Understocking", "Overstocking", "Sufficient", "Median_cover", "To_replenish", "Excess"]]


def overview_tab(meta, X, spec, rules, period):
    pred = predictor.predict_test(spec, X)
    full = pd.concat([meta.reset_index(drop=True), pd.Series(pred, name="Predicted_Units")], axis=1)
    full = pd.concat([full, rec.assess(pred, full["Inventory_Level"], rules)], axis=1)
    full = full[(full[DATE_COL].dt.date >= period[0]) & (full[DATE_COL].dt.date <= period[1])]

    with _box():
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 0.8], **BOTTOM)
        stores = f1.multiselect("Store", sorted(full["Store_ID"].unique()), placeholder="All stores")
        cats = f2.multiselect("Category", sorted(full["Product_Category"].dropna().unique()), placeholder="All categories")
        statuses = f3.multiselect("Inventory status", list(STATUS_COLORS), placeholder="All statuses")
        high_only = f4.toggle("⭐ High demand only")
        once = st.toggle("Count each store-product once (its latest record in the period)", value=True,
                         help="The same store-product appears on many days. Counting every day would count its stock many times "
                              "and add up its replenishment and excess units over and over.")
    base = full                                           # every daily record in the period, before the status / demand filters
    if stores:
        base = base[base["Store_ID"].isin(stores)]
    if cats:
        base = base[base["Product_Category"].isin(cats)]
    if base.empty:
        st.info("No records match these filters.")
        return

    table = base.sort_values(DATE_COL, kind="stable").drop_duplicates(ITEM_KEY, keep="last") if once else base
    unit = "items" if once else "records"
    if statuses:
        table = table[table["Status"].isin(statuses)]
    if high_only:
        table = table[table["High_Demand"]]
    if table.empty:
        st.info("No records match these filters.")
        return

    n = len(table)
    # Cards (not st.metric) so the full wording is shown instead of being cut with "..."
    status_cards = [(f"{STATUS_ICONS[stat]} {stat}", f"{int((table['Status'] == stat).sum()):,}",
                     f"{(table['Status'] == stat).mean():.0%} of {unit}") for stat in STATUS_COLORS]
    cards([(unit.capitalize(), f"{n:,}", f"{period[0]:%d %b} to {period[1]:%d %b %Y}")] + status_cards)
    cards([("⭐ High demand", f"{int(table['High_Demand'].sum()):,}", f"{table['High_Demand'].mean():.0%} of {unit}"),
           ("Units to replenish", f"{int(table['Order_Qty'].sum()):,}",
            "across understocked items" if once else "summed over daily records, so a store-product is counted on every day"),
           ("Excess units", f"{int(table['Excess_Units'].sum()):,}",
            "above target, overstocked items" if once else "summed over daily records, so a store-product is counted on every day"),
           ("Median days of cover", f"{table['Cover_Days'].median():.1f}",
            f"limits: {rules.understock_days} to {rules.overstock_days} days")])
    st.caption((f"Each store-product is counted once, using its latest record in the period (that day's stock and predicted demand). "
                if once else "Every daily record is counted, so one store-product can appear many times. ")
               + "Predicted demand uses each record's own-day price, discount, footfall and marketing: it shows how the model reads "
                 "those conditions, not a forecast made in advance.")

    t_charts, t_list, t_group = st.tabs(["📈 Charts", "📋 Priority list", "🏬 Store & category breakdown"])

    with t_charts:
        left, right = st.columns(2)
        with left:
            st.markdown(f"**{unit.capitalize()} by status**")
            st.altair_chart(charts.status_bar(table, unit.capitalize()), **STRETCH)
            st.markdown("**Days of cover**")
            st.altair_chart(charts.cover_histogram(table, rules, unit.capitalize()), **STRETCH)
            st.caption("Each bar counts the items with that many days of cover. Dashed lines mark the understocking and overstocking limits.")
        with right:
            st.markdown("**Status by category**")
            st.altair_chart(charts.status_by_category(table, unit), **STRETCH)
            st.markdown("**Status over time**")
            weekly = (base.assign(Week=base[DATE_COL].dt.to_period("W").dt.start_time)
                      .groupby(["Week", "Status"]).size().unstack(fill_value=0).stack()      # a week with no record of a status counts as 0
                      .reset_index(name="Rows").rename(columns={"Week": "Date"}))
            if weekly["Date"].nunique() < 2:
                st.caption("Needs at least two weeks of data: widen the date range in the sidebar.")
            else:
                st.altair_chart(charts.status_over_time(weekly), **STRETCH)
                st.caption("Share of all daily records in each week (weekly, because the number of records per day varies a lot). "
                           "The status and high-demand filters do not apply here, otherwise the chart would be 100% of one status. "
                           "The first and last week may be partial.")

    with t_list:
        st.caption("Highest priority first: low cover (understocking) and large excess (overstocking) rank above sufficient stock; high-demand items get a bonus.")
        a, b = st.columns([1, 3], **BOTTOM)
        top_n = a.selectbox("Rows to show", [100, 250, 500, 1000], index=2)
        b.download_button("Download this view (CSV)", table.sort_values("Priority", ascending=False).to_csv(index=False),
                          "inventory_recommendations.csv", "text/csv")
        show = table.sort_values(["Priority", "Cover_Days"], ascending=[False, True]).head(top_n).copy()
        show["Status"] = show["Status"].map(rec.label)
        show[DATE_COL] = show[DATE_COL].dt.date
        cols = [DATE_COL, "Store_ID", "Product_ID", "Product_Category", "Product_Subcategory", "Inventory_Level",
                "Predicted_Units", "Cover_Days", "Status", "High_Demand", "Priority", "Action"]
        st.dataframe(show[cols], hide_index=True, **STRETCH, height=460, column_config={
            "Predicted_Units": st.column_config.NumberColumn("Predicted units", format="%.1f"),
            "Inventory_Level": st.column_config.NumberColumn("Stock"),
            "Cover_Days": st.column_config.NumberColumn("Cover (days)", format="%.1f"),
            "High_Demand": st.column_config.CheckboxColumn("High demand"),
            "Priority": st.column_config.ProgressColumn("Priority", min_value=0, max_value=100, format="%.0f"),
            "Product_Category": "Category", "Product_Subcategory": "Subcategory", "Store_ID": "Store", "Product_ID": "Product"})
        st.caption(f"Showing the top {min(top_n, n):,} of {n:,} {unit}. Predictions: {spec.name}, on the held-out test period.")

    with t_group:
        by = st.radio("Group by", ["Store", "Category", "Subcategory"], horizontal=True)
        field = {"Store": "Store_ID", "Category": "Product_Category", "Subcategory": "Product_Subcategory"}[by]
        grouped = _group_table(table.dropna(subset=[field]), field)
        left, right = st.columns([1, 1.3])
        with left:
            st.altair_chart(charts.status_share(table, field, unit), **STRETCH)
        with right:
            st.dataframe(grouped, hide_index=True, **STRETCH, height=min(460, 35 * (len(grouped) + 1) + 3), column_config={
                field: by, "Records": unit.capitalize(),
                "Median_cover": st.column_config.NumberColumn("Median cover (days)", format="%.1f"),
                "To_replenish": st.column_config.NumberColumn("Units to replenish", format="%d"),
                "Excess": st.column_config.NumberColumn("Excess units", format="%d")})
        st.caption("Sorted by the number of understocked first, then overstocked, so the places that need attention come first.")


# ─────────────────────────────────────────────
# Tab 2: Predict and recommend
# ─────────────────────────────────────────────
def predict_tab(models, spec, rules):
    lk = data.lookups()
    model = predictor.get_model(spec)
    form, result = st.columns([1, 1.6], gap="large")

    with form:
        st.markdown('<span class="sticky-form"></span>', unsafe_allow_html=True)
        st.subheader("Scenario")
        # Only combinations that exist in the data can be chosen: store -> category -> subcategory -> product.
        # (A product ID is not tied to one category in this dataset, so the product list depends on the three above it.)
        a, date_col = st.columns(2)                                # the date is drawn into date_col further down, once the record is known
        store = a.selectbox("Store", lk["stores"])
        today = dt.date.today()                                    # the computer's date; the picker allows one year ahead
        last_day = max(today + dt.timedelta(days=365), lk["date_min"])
        a, b = st.columns(2)
        category = a.selectbox("Category", data.categories_in_store(store))
        subcategory = b.selectbox("Subcategory", data.subcategories_in_store(store, category))
        typ = lk["typical"].loc[(category, subcategory)]

        a, b = st.columns(2)
        product = a.selectbox("Product", data.products_in_store(store, category, subcategory),
                              help="Only products recorded in this store under this category and subcategory.")
        key = f"{store}-{product}-{category}-{subcategory}"       # a new choice resets the defaults below
        latest = data.latest_inventory(store, product, category, subcategory)
        inv_default = latest[0] if latest else int(typ["inventory"])
        stock_date = latest[1] if latest else None
        inv_help = f"Latest record: {latest[1]}" if latest else "No record for this store/product: using the category median."
        inventory = b.number_input("Stock on hand (units)", 0, 5000, inv_default, key=f"inv-{key}", help=inv_help)

        # Date defaults to the date of the same record as the stock figure; with no record it falls back to today.
        date_default = pd.Timestamp(stock_date).date() if stock_date else today
        date_default = min(max(date_default, lk["date_min"]), last_day)
        with date_col:
            date = st.date_input("Date", date_default, min_value=lk["date_min"], max_value=last_day, key=f"date-{key}",
                                 help="Defaults to the date of the latest record for this product; change it to plan another day.")

        a, b = st.columns(2)
        price = a.number_input("Unit price", 0.5, 5000.0, float(round(typ["price"], 2)), step=1.0, key=f"price-{category}-{subcategory}")
        discount = b.select_slider("Discount %", lk["discounts"], value=0)
        a, b = st.columns(2)
        promotion = a.toggle("Promotion running", value=discount > 0, key=f"promo-{discount}", help="Always on when there is a discount.")
        holiday = b.toggle("Holiday")

        with st.expander("More conditions"):
            a, b = st.columns(2)
            weather = a.selectbox("Weather", lk["weather"])
            st_default = data.latest_store_type(store, product, category, subcategory) or lk["store_type"][store]
            store_type = b.selectbox("Store type", lk["store_types"], index=lk["store_types"].index(st_default), key=f"st-{key}")
            a, b = st.columns(2)
            marketing = a.number_input("Marketing spend", 0.0, 20000.0, float(round(typ["marketing"], 0)), step=100.0, key=f"mk-{category}-{subcategory}")
            footfall = b.number_input("Customer footfall", 0, 3000, int(typ["footfall"]), step=10, key=f"ff-{category}-{subcategory}")
            competitor = st.number_input("Competitor price", 0.5, 5000.0, float(round(price / typ["price_gap"], 2)), step=1.0, key=f"cp-{key}-{price}")
            st.caption("Footfall and marketing spend are same-day values: for a future date, enter the planned or expected figures "
                       "(the typical values are only a starting point).")

    values = dict(month=date.month, unit_price=price, discount=discount, promotion=promotion or discount > 0, promo_toggle=promotion, holiday=holiday,
                  marketing=marketing, footfall=footfall, competitor_price=competitor, category=category,
                  subcategory=subcategory, weather=weather, store_type=store_type)
    X = predictor.encode(predictor.build_inputs(**values))
    pred = float(model.predict(X)[0])
    res = rec.assess([pred], [inventory], rules).iloc[0]

    with result:
        st.subheader("Recommendation")
        msg = f"**{res['Status']}.** {res['Action']}."
        {"Understocking": st.error, "Overstocking": st.warning, "Sufficient stock": st.success}[res["Status"]](msg, icon=STATUS_ICONS[res["Status"]])
        if res["High_Demand"]:
            st.info(f"⭐ High-demand alert: {pred:.0f} units is above the {rules.high_demand_units:.0f}-unit threshold.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Demand (units/day)", f"{pred:.1f}")
        m2.metric("Stock on hand", f"{inventory:,}")
        m3.metric("Days of cover", f"{res['Cover_Days']:.1f}")

        # Tab names are fixed so the selected tab does not jump back when an input changes.
        t_stock, t_promo, t_reorder, t_models = st.tabs(["📦 Stock & demand", "🏷️ Promotion", "📅 Reorder", "🧮 Models"])

        with t_stock:
            st.markdown("**Stock vs demand**")
            st.altair_chart(charts.stock_vs_demand(inventory, pred, rules), **STRETCH)
            st.markdown("**What if the discount changes?**")
            sweep = []
            for d in lk["discounts"]:
                v = _at_discount(values, d)                            # same promotion rule as the headline number and the Promotion tab
                sweep.append({"Discount": d, "Predicted": float(model.predict(predictor.encode(predictor.build_inputs(**v)))[0])})
            st.altair_chart(charts.what_if_line(pd.DataFrame(sweep), "Discount", "Discount %", current=discount), **STRETCH)
            lo, hi = sweep[0], sweep[-1]
            st.caption(f"Dots = the model's answer at each discount level in the data; the curve joins them smoothly, because the effect of a discount is not a straight line. "
                       f"The ringed dot is the current scenario. Predicted units go from {lo['Predicted']:.1f} at {lo['Discount']}% to {hi['Predicted']:.1f} at {hi['Discount']}%. "
                       "A promotion is assumed whenever the discount is above 0 (or the Promotion toggle is on), the same rule as the headline number and the Promotion tab. "
                       "The axis starts at 0 so the size of the effect is not exaggerated. This is what the model links to a discount in past data, not a measured price response.")

        with t_promo:
            if res["Status"] == rec.OVER:
                promo_panel(pred, inventory, discount, price, values, model, lk, rules, res)
            else:
                st.info("Promotion advice appears here when the item is overstocked.")

        with t_reorder:
            gap = (date - stock_date).days if stock_date else 0
            if stock_date and inventory == inv_default and gap > 7:
                st.warning(f"The stock figure is from {stock_date:%d %b %Y}, {gap} days before the scenario date. The plan treats it as the "
                           f"stock on {date:%d %b %Y}; enter the current stock if it has changed.", icon="🕒")
            replenish_panel(inventory, date, rules, res, values, model)

        with t_models:
            st.markdown("**Compare with the other models**")
            rows = []
            for m in models:
                p = float(predictor.get_model(m).predict(X)[0])
                rows.append({"Model": m.name, "Predicted units": round(p, 1), "Status": rec.label(rec.assess([p], [inventory], rules).iloc[0]["Status"])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)


# ─────────────────────────────────────────────
# Promotion suggestion for overstocked items (used inside the Predict & recommend tab)
# ─────────────────────────────────────────────
def promo_panel(pred, inventory, discount, price, values, model, lk, rules, res):
    """When the item is overstocked, test higher discounts with the model and suggest the smallest one that works."""
    if res["Status"] != rec.OVER:
        return

    def predict_at(d):                      # same scenario, only the discount changes (a promotion is running if d > 0)
        v = _at_discount(values, d)
        return float(model.predict(predictor.encode(predictor.build_inputs(**v)))[0])

    adv = rec.suggest_promotion(pred, inventory, discount, lk["discounts"], predict_at, rules, unit_price=price)
    top = max(lk["discounts"])
    opt = adv.options
    base = opt.iloc[0]
    if adv.reason == "max_already":
        st.info(f"The current {discount}% discount is already the highest level seen in the data ({top}%). "
                "Reduce future orders or move stock to another store instead.")
        return
    if adv.reason == "no_effect":
        st.info("The model does not expect a higher discount to lift demand for this item, so a promotion is unlikely "
                "to clear the excess. Reduce future orders or move stock to another store instead.")
        return
    best = opt[opt["Recommended"]].iloc[0]
    if adv.reaches_target:
        st.success(f"Run a **{adv.discount}% discount**. It is the smallest discount expected to bring stock down "
                   f"to the {rules.target_days}-day target.", icon="✅")
    else:
        tail = ("That is back under the overstocking limit; pair it with smaller future orders."
                if adv.clears_overstock else
                "Stock would still be overstocked, so also reduce future orders or transfer stock.")
        st.warning(f"Even the highest discount seen in the data ({top}%) only lowers cover to "
                   f"{best['Cover_Days']:.1f} days (target {rules.target_days}). {tail}", icon="⚠️")

    cards([("Discount", f"{adv.discount}%", f"{adv.discount - discount:+d} pts vs now"),
           ("Price after", f"{best['Price_After_Discount']:,.2f}",
            f"{best['Price_After_Discount'] - base['Price_After_Discount']:+,.2f}"),
           ("Demand/day", f"{best['Predicted_Units']:.1f}", f"{best['Predicted_Units'] - base['Predicted_Units']:+.1f}"),
           ("Days of cover", f"{best['Cover_Days']:.1f}", f"{best['Cover_Days'] - base['Cover_Days']:+.1f}")])

    st.altair_chart(charts.promo_cover_curve(opt, rules), **STRETCH)
    st.caption(f"Cover at each discount, predicted by {model.name} with the promotion switched on (dots = tested levels, curve = smooth join; it falls faster than a straight line because cover is stock divided by demand). "
               f"Estimated daily sales value: {base['Daily_Sales_Value']:,.0f} now, {best['Daily_Sales_Value']:,.0f} with the suggested discount.")
    with st.expander("All discount levels tested"):
        show = opt.copy()
        show["Status"] = show["Status"].map(rec.label)
        st.dataframe(show, hide_index=True, **STRETCH, column_config={
            "Discount": st.column_config.NumberColumn("Discount %"),
            "Predicted_Units": st.column_config.NumberColumn("Predicted units", format="%.1f"),
            "Cover_Days": st.column_config.NumberColumn("Cover (days)", format="%.1f"),
            "Price_After_Discount": st.column_config.NumberColumn("Price after discount", format="%.2f"),
            "Daily_Sales_Value": st.column_config.NumberColumn("Daily sales value", format="%.0f"),
            "Recommended": st.column_config.CheckboxColumn("Suggested")})


# ─────────────────────────────────────────────
# Reorder timing for sufficient / overstocked items (used inside the Predict & recommend tab)
# ─────────────────────────────────────────────
def replenish_panel(inventory, start, rules, res, values, model):
    """Sufficient stock: when to place the next order. Overstocking: the date before which not to reorder.
    Understocking: order today; the chart shows how stock moves until the delivery arrives.

    Demand is forecast one day at a time: the model (which predicts a single day from that day's own conditions) is run for
    every day from `start`, with the season (month, holiday odds, footfall, marketing) changing day by day."""
    lead = int(st.session_state.get("lead_time_days", 7))
    daily_pred = predictor.forecast_daily(values, start, 180, model, data.seasonal_profile())
    plan = rec.plan_replenishment_daily(daily_pred, inventory, rules, lead)
    # How far off a day's forecast typically is: the test RMSE of the selected model (per record, i.e. per item and day)
    scores = st.session_state.get("rmse_by_model", {})
    sigma = float(scores.get(getattr(model, "name", None), np.mean(list(scores.values())) if scores else 11.0))
    early, late = rec.order_window(daily_pred, inventory, rules, lead, sigma)
    order_date = start + dt.timedelta(days=plan.order_day)
    arrival_date = start + dt.timedelta(days=plan.arrival_day)
    early_date, late_date = start + dt.timedelta(days=early), start + dt.timedelta(days=late)
    over = res["Status"] == rec.OVER
    under = res["Status"] == rec.UNDER
    when = "today" if plan.order_day == 0 else f"in about {plan.order_day} days"
    span = (f"{early_date:%d %b}" if early == late else f"{early_date:%d %b} to {late_date:%d %b}")
    if plan.stockout_risk:
        st.error(f"Order **today**. With a {lead}-day lead time, stock is expected to run out before the delivery arrives.", icon="🚨")
    elif under:
        st.warning(f"Order **today**. Stock is already below the {rules.understock_days}-day limit. An order placed now should arrive "
                   f"about {arrival_date:%d %b %Y} ({lead}-day lead time); the chart shows the stock until then.", icon="⚠️")
    elif plan.order_now:
        st.warning(f"Order **today**. With a {lead}-day lead time, stock would fall below the {rules.understock_days}-day "
                   "limit before a later order could arrive.", icon="⚠️")
    elif over:
        st.info(f"Do not reorder until about **{order_date:%d %b %Y}** ({when}); likely between {span}. Stock is well above need, so ordering earlier would add to the excess.", icon="⏳")
    else:
        st.success(f"Place the next order around **{order_date:%d %b %Y}** ({when}); likely between {span}. "
                   f"It should arrive about {arrival_date:%d %b %Y}, as stock reaches the {rules.understock_days}-day limit.", icon="📅")

    # Expected stock with ranges that widen with time (a formula from the model's typical error, no random runs)
    fan = rec.stock_fan(plan, sigma)
    fan = fan.assign(Date=[pd.Timestamp(start) + pd.Timedelta(days=int(d)) for d in fan["Day"]])
    p_out = rec.stockout_chance(plan, sigma)
    lo, hi = rec.arrival_range(plan, sigma)             # stock left just BEFORE the delivery is added
    cards([("Order around", f"{order_date:%d %b %Y}", f"likely {span}" if early != late else when),
           ("Expected arrival", f"{arrival_date:%d %b %Y}", f"{lead}-day lead time"),
           ("Order (units)", f"{plan.order_qty:,}", f"to {rules.target_days}-day cover"),
           ("Stock on arrival", f"about {plan.stock_at_arrival:,}", f"likely {lo:,} to {hi:,}")])
    unit = st.radio("Show stock as", ["Units", "Days of cover"], horizontal=True, key="reorder_unit",
                    help="Days of cover = how many days the stock lasts at the forecast demand. The reorder floor and the target are flat lines in this view.")
    cover_view = unit == "Days of cover"
    show_paths = st.toggle("Show example sales paths", value=True, key="reorder_show_paths",
                           help="A few random but plausible runs of daily sales, to show how jagged real stock is. "
                                "The dark line is still the expected stock.")
    if show_paths and st.button("Draw new paths", key="reorder_redraw"):
        st.session_state["reorder_seed"] = int(st.session_state.get("reorder_seed", 0)) + 1
    paths = None
    if show_paths:
        sim = rec.simulate_stock(daily_pred, inventory, plan, sigma, n_show=5, seed=int(st.session_state.get("reorder_seed", 0)))
        paths = sim.paths.assign(Date=[pd.Timestamp(start) + pd.Timedelta(days=int(d)) for d in sim.paths["Day"]])
    if cover_view:
        for col in ("Stock", "Low", "High", "Low50", "High50"):
            fan[col] = rec.cover_in_days(daily_pred, fan["Day"], fan[col])
        fan["Limit"] = float(rules.understock_days)
        if paths is not None:
            paths["Stock"] = rec.cover_in_days(daily_pred, paths["Day"], paths["Stock"])
    st.altair_chart(charts.replenish_timeline(fan, order_date, arrival_date, window=(early_date, late_date), unit=unit,
                                              target=rules.target_days if cover_view else None, paths=paths), **STRETCH)
    risk = "under 1%" if p_out < 0.01 else f"{p_out:.0%}"
    st.caption(f"Chance of running out before the delivery arrives: {risk}.")


# ─────────────────────────────────────────────
# Tab 3: Model comparison (the tab itself is in comparison.py; the metrics come from model/evaluation.py)
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def run():
    st.set_page_config(page_title="SmartStock AI", page_icon="📦", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("SmartStock AI")
    st.caption("Smart retail inventory prediction and optimisation")

    missing = data.missing_data_files()
    if missing:
        st.error("Data files not found:\n\n" + "\n".join(f"- `{p}`" for p in missing))
        st.code("python src/backend/pipeline.py --skip-training", language="bash")
        st.stop()
    models = predictor.available_models()
    if not models:
        st.error("No trained models found in `model/`. Train them first:")
        st.code("python src/backend/pipeline.py", language="bash")
        st.stop()

    mtime = TEST_FILE.stat().st_mtime
    meta, X, y = data.load_test(mtime)
    # Test RMSE from the saved results, the same numbers as the Model comparison tab (recomputing here from clipped predictions
    # could name a different "best"); only a model without saved results is scored here.
    saved, _ = results.load_scores()
    saved_rmse = {r.Model: float(r.RMSE) for r in saved.itertuples() if r.Version in ("Tuned", "Baseline")} if not saved.empty else {}
    st.session_state["rmse_by_model"] = {m.name: saved_rmse[m.name] if m.name in saved_rmse
                                         else evaluate_model(y, predictor.predict_test(m, X))["RMSE"] for m in models}
    spec, rules, period = sidebar(models, data.train_sales_distribution(), meta[DATE_COL])
    st.sidebar.subheader("Supplier lead time")
    st.sidebar.slider("Days from placing an order to delivery", 1, 30, 7, key="lead_time_days")

    skipped = [m.name for m in MODELS if m not in models]
    if skipped:
        st.sidebar.warning("Not trained yet: " + ", ".join(skipped))

    tab1, tab2, tab3 = st.tabs(["📊 Inventory overview", "🔮 Predict & recommend", "🧪 Model comparison"])
    with tab1:
        overview_tab(meta, X, spec, rules, period)
    with tab2:
        predict_tab(models, spec, rules)
    with tab3:
        comparison_tab(meta, X, y)