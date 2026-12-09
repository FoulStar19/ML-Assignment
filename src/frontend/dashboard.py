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
from .config import (MODELS, TEST_FILE, DATE_COL, HIGH_DEMAND_PCT, OVERSTOCK_DAYS, SAFETY_MARGIN_PCT, STATUS_COLORS, STATUS_ICONS,
                     TARGET, TARGET_DAYS, UNDERSTOCK_DAYS)
from model.evaluation import evaluate_model     # same metric code as the training scripts (config puts the project root on sys.path)

REORDER_HORIZON = 180                  # days of seasonal forecast behind the reorder plan (demand stays flat after that)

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
    st.session_state.setdefault("safety_margin", SAFETY_MARGIN_PCT)
    margin = st.sidebar.slider("Safety margin on predicted demand (%)", 0, 50, key="safety_margin",
                               help="The models tend to under-predict. This adds the chosen % to every predicted daily demand before days of "
                                    "cover, order quantities and reorder dates are worked out. 0 = use the prediction as it is.")
    suggestion = results.suggested_margin(results.load_rolling()[0], spec.name)
    if suggestion and suggestion[1] > 0:
        st.sidebar.caption(f"{spec.name} under-predicts weekly totals by {abs(suggestion[0]):.1f}% on the test period "
                           f"(rolling evaluation); a margin of about {suggestion[1]}% cancels that.")
        st.sidebar.button(f"Use {min(suggestion[1], 50)}%", on_click=st.session_state.update,
                          kwargs={"safety_margin": min(suggestion[1], 50)})
    rules = rec.Rules(under, over, target, rec.high_demand_threshold(y_all, pct), float(margin))
    st.sidebar.caption(f"Days of cover = stock ÷ predicted daily units"
                       + (f" × (1 + {margin}% safety margin)" if margin else "")
                       + f". High demand = at least {rules.high_demand_units:.0f} units (judged on the prediction itself).")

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
    table = pd.concat([meta.reset_index(drop=True), pd.Series(pred, name="Predicted_Units")], axis=1)
    table = pd.concat([table, rec.assess(pred, table["Inventory_Level"], rules)], axis=1)
    table = table[(table[DATE_COL].dt.date >= period[0]) & (table[DATE_COL].dt.date <= period[1])]

    with _box():
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 0.8], **BOTTOM)
        stores = f1.multiselect("Store", sorted(table["Store_ID"].unique()), placeholder="All stores")
        cats = f2.multiselect("Category", sorted(table["Product_Category"].dropna().unique()), placeholder="All categories")
        statuses = f3.multiselect("Inventory status", list(STATUS_COLORS), placeholder="All statuses")
        high_only = f4.toggle("⭐ High demand only")
    if stores:
        table = table[table["Store_ID"].isin(stores)]
    if cats:
        table = table[table["Product_Category"].isin(cats)]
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
                     f"{(table['Status'] == stat).mean():.0%} of records") for stat in STATUS_COLORS]
    cards([("Records", f"{n:,}", f"{period[0]:%d %b} to {period[1]:%d %b %Y}")] + status_cards)
    cards([("⭐ High demand", f"{int(table['High_Demand'].sum()):,}", f"{table['High_Demand'].mean():.0%} of records"),
           ("Units to replenish", f"{int(table['Order_Qty'].sum()):,}", "across understocked records"),
           ("Excess units", f"{int(table['Excess_Units'].sum()):,}", "above target, overstocked records"),
           ("Median days of cover", f"{table['Cover_Days'].median():.1f}",
            f"limits: {rules.understock_days} to {rules.overstock_days} days")])

    t_charts, t_list, t_group = st.tabs(["📈 Charts", "📋 Priority list", "🏬 Store & category breakdown"])

    with t_charts:
        left, right = st.columns(2)
        with left:
            st.markdown("**Records by status**")
            st.altair_chart(charts.status_bar(table), **STRETCH)
            st.markdown("**Days of cover**")
            st.altair_chart(charts.cover_histogram(table, rules), **STRETCH)
            st.caption("Dashed lines mark the understocking and overstocking limits.")
        with right:
            st.markdown("**Status by category**")
            st.altair_chart(charts.status_by_category(table), **STRETCH)
            st.markdown("**Status over time**")
            daily = table.groupby([table[DATE_COL].dt.normalize(), "Status"]).size().reset_index(name="Rows")
            daily = daily.rename(columns={DATE_COL: "Date"})
            st.altair_chart(charts.status_over_time(daily), **STRETCH)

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
        st.caption(f"Showing the top {min(top_n, n):,} of {n:,} records. Predictions: {spec.name}, on the held-out test period."
                   + (f" Cover, status and order quantities include a {rules.safety_margin:g}% safety margin; Predicted units do not." if rules.safety_margin else ""))

    with t_group:
        by = st.radio("Group by", ["Store", "Category", "Subcategory"], horizontal=True)
        field = {"Store": "Store_ID", "Category": "Product_Category", "Subcategory": "Product_Subcategory"}[by]
        grouped = _group_table(table.dropna(subset=[field]), field)
        left, right = st.columns([1, 1.3])
        with left:
            st.altair_chart(charts.status_share(table.dropna(subset=[field]), field), **STRETCH)
        with right:
            st.dataframe(grouped, hide_index=True, **STRETCH, height=min(460, 35 * (len(grouped) + 1) + 3), column_config={
                field: by, "Median_cover": st.column_config.NumberColumn("Median cover (days)", format="%.1f"),
                "To_replenish": st.column_config.NumberColumn("Units to replenish", format="%d"),
                "Excess": st.column_config.NumberColumn("Excess units", format="%d")})
        st.caption("Sorted by the number of understocked records first, then overstocked, so the places that need attention come first.")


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
        a, b = st.columns(2)
        store = a.selectbox("Store", lk["stores"])
        today = dt.date.today()                                    # the computer's date; the picker allows one year ahead
        last_day = max(today + dt.timedelta(days=365), lk["date_min"])
        date = b.date_input("Date", min(max(today, lk["date_min"]), last_day), min_value=lk["date_min"], max_value=last_day)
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
        inv_help = f"Latest record: {latest[1]}" if latest else "No record for this store/product: using the category median."
        inventory = b.number_input("Stock on hand (units)", 0, 5000, inv_default, key=f"inv-{key}", help=inv_help)

        a, b = st.columns(2)
        price = a.number_input("Unit price", 0.5, 5000.0, float(round(typ["price"], 2)), step=1.0, key=f"price-{category}-{subcategory}")
        discount = b.select_slider("Discount %", lk["discounts"], value=0)
        a, b = st.columns(2)
        promotion = a.toggle("Promotion running", value=discount > 0, key=f"promo-{discount}")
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

    values = dict(month=date.month, unit_price=price, discount=discount, promotion=promotion, holiday=holiday,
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
        if rules.safety_margin:
            st.caption(f"Cover is based on {float(rec.planning_demand(pred, rules)):.1f} units/day: the prediction plus a {rules.safety_margin:g}% safety margin.")

        # Tab names are fixed so the selected tab does not jump back when an input changes.
        t_stock, t_promo, t_reorder, t_models = st.tabs(["📦 Stock & demand", "🏷️ Promotion", "📅 Reorder", "🧮 Models"])

        with t_stock:
            st.markdown("**Stock vs demand**")
            st.altair_chart(charts.stock_vs_demand(inventory, float(rec.planning_demand(pred, rules)), rules), **STRETCH)
            st.markdown("**What if the discount changes?**")
            sweep = []
            for d in lk["discounts"]:
                v = {**values, "discount": d}
                sweep.append({"Discount": d, "Predicted": float(model.predict(predictor.encode(predictor.build_inputs(**v)))[0])})
            st.altair_chart(charts.what_if_line(pd.DataFrame(sweep), "Discount", "Discount %"), **STRETCH)

        with t_promo:
            if res["Status"] == rec.OVER:
                promo_panel(pred, inventory, discount, price, values, model, lk, rules, res)
            else:
                st.info("Promotion advice appears here when the item is overstocked.")

        with t_reorder:
            if res["Status"] == rec.UNDER:
                st.info(f"Stock is already below the {rules.understock_days}-day limit, so the advice is to replenish now "
                        f"(see the recommendation above).")
            else:
                seasonal = st.toggle("Use the seasonal forecast", value=True, key="reorder_seasonal",
                                     help="On: demand follows the model's day-by-day forecast, so a coming peak brings the order date forward. "
                                          "Off: demand stays at today's prediction.")
                daily = (predictor.forecast_daily(values, pd.Timestamp(date), REORDER_HORIZON, model, data.seasonal_profile())
                         if seasonal else None)
                replenish_panel(pred, inventory, date, rules, res, daily)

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
        v = {**values, "discount": d, "promotion": d > 0}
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
    st.caption(f"Cover at each discount, predicted by {model.name} with the promotion switched on. "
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
def replenish_panel(pred, inventory, start, rules, res, daily=None):
    """Sufficient stock: when to place the next order. Overstocking: the date before which not to reorder."""
    if res["Status"] == rec.UNDER:          # understocking already says "replenish now"
        return
    lead = int(st.session_state.get("lead_time_days", 7))
    plan = (rec.plan_replenishment_seasonal(daily, inventory, rules, lead) if daily is not None
            else rec.plan_replenishment(pred, inventory, rules, lead))
    order_date = start + dt.timedelta(days=plan.order_day)
    arrival_date = start + dt.timedelta(days=plan.arrival_day)
    over = res["Status"] == rec.OVER
    when = "today" if plan.order_day == 0 else f"in {plan.order_day} days"
    if plan.stockout_risk:
        st.error(f"Order **today**. With a {lead}-day lead time, stock is expected to run out before the delivery arrives.", icon="🚨")
    elif plan.order_now:
        st.warning(f"Order **today**. With a {lead}-day lead time, stock would fall below the {rules.understock_days}-day "
                   "limit before a later order could arrive.", icon="⚠️")
    elif over:
        st.info(f"Do not reorder until **{order_date:%d %b %Y}** ({when}). Stock is well above need, so ordering earlier would add to the excess.", icon="⏳")
    else:
        st.success(f"Place the next order on **{order_date:%d %b %Y}** ({when}) so it arrives on {arrival_date:%d %b %Y}, "
                   f"as stock reaches the {rules.understock_days}-day limit.", icon="📅")

    cards([("Order date", f"{order_date:%d %b %Y}", when),
           ("Arrives", f"{arrival_date:%d %b %Y}", f"{lead}-day lead time"),
           ("Order (units)", f"{plan.order_qty:,}", f"to {rules.target_days}-day cover"),
           ("Stock on arrival", f"{plan.stock_at_arrival:,}", f"{plan.days_to_limit:.0f} days to limit")])

    proj = plan.projection.assign(Date=[pd.Timestamp(start) + pd.Timedelta(days=int(d)) for d in plan.projection["Day"]])
    st.altair_chart(charts.replenish_timeline(proj, plan.limit_units, order_date, arrival_date), **STRETCH)
    margin_text = f" + {rules.safety_margin:g}% safety margin" if rules.safety_margin else ""
    if daily is not None:
        soon, first = float(np.mean(rec.planning_demand(daily[:30], rules))), float(rec.planning_demand(daily[0], rules))
        st.caption(f"Demand follows the seasonal forecast: {soon:.1f} units/day on average over the next 30 days ({first:.1f} on day 1"
                   f"{margin_text}). Footfall, marketing and holidays are the typical pattern of each calendar day; price, discount, "
                   f"weather and store type are as in the scenario. The order is placed {lead} days before the limit "
                   "(set the lead time in the sidebar). Real demand varies, so treat the date as an estimate.")
    else:
        st.caption(f"Assumes demand stays at {float(rec.planning_demand(pred, rules)):.1f} units per day (the prediction{margin_text}) "
                   f"and the order is placed {lead} days before the limit (set the lead time in the sidebar). "
                   "Real demand varies, so treat the date as an estimate.")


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
    st.session_state["rmse_by_model"] = {m.name: evaluate_model(y, predictor.predict_test(m, X))["RMSE"] for m in models}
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
        comparison_tab(meta, X, y, rules)