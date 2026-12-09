"""Rule-based inventory recommender: predicted demand vs. stock on hand. Pure functions, no Streamlit."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import HIGH_DEMAND_PCT, OVERSTOCK_DAYS, STATUS_ICONS, TARGET_DAYS, UNDERSTOCK_DAYS

UNDER, OVER, OK = "Understocking", "Overstocking", "Sufficient stock"


@dataclass(frozen=True)
class Rules:
    understock_days: int = UNDERSTOCK_DAYS
    overstock_days: int = OVERSTOCK_DAYS
    target_days: int = TARGET_DAYS
    high_demand_units: float = 47.0        # set from the sales history (HIGH_DEMAND_PCT percentile)
    safety_margin: float = 0.0             # % added to the predicted daily units before cover / order quantities are worked out
                                           # (the models under-predict, so 10 means "plan for 10% more demand than predicted")


def planning_demand(pred, rules: "Rules"):
    """Predicted daily units plus the safety margin: the demand that cover, order quantities and reorder dates are based on."""
    return np.asarray(pred, dtype=float) * (1 + rules.safety_margin / 100)


def high_demand_threshold(sales, pct=HIGH_DEMAND_PCT) -> float:
    return float(np.percentile(sales, pct))


def assess(pred, inventory, rules: Rules) -> pd.DataFrame:
    """Status, advice and priority for each (predicted units, stock) pair.

    Days of cover = stock / predicted daily units. Below `understock_days` -> understocking,
    above `overstock_days` -> overstocking, otherwise sufficient. Replenish / trim to `target_days` of cover.
    The predicted units are first raised by `rules.safety_margin` %; the high-demand flag still uses the raw prediction,
    because its threshold comes from real sales.
    Priority (0-100): understocking 50-100 (the lower the cover, the higher), overstocking 0-50
    (the larger the excess, the higher), sufficient 0; high-demand items get +10.
    """
    pred = np.asarray(pred, dtype=float)
    inv = np.asarray(inventory, dtype=float)
    need = planning_demand(pred, rules)                       # prediction + safety margin
    cover = inv / np.maximum(need, 0.5)
    status = np.select([cover < rules.understock_days, cover > rules.overstock_days], [UNDER, OVER], OK)
    target_units = need * rules.target_days
    order_qty = np.where(status == UNDER, np.ceil(np.maximum(target_units - inv, 0)), 0).astype(int)
    excess = np.where(status == OVER, np.floor(np.maximum(inv - target_units, 0)), 0).astype(int)
    high = pred >= rules.high_demand_units
    under_p = 50 + 50 * np.clip(1 - cover / rules.understock_days, 0, 1)
    over_p = 50 * np.clip((cover - rules.overstock_days) / rules.overstock_days, 0, 1)
    priority = np.where(status == UNDER, under_p, np.where(status == OVER, over_p, 0)) + 10 * high
    action = np.select(
        [status == UNDER, status == OVER],
        [[f"Replenish about {q:,} units" for q in order_qty], [f"Reduce future orders (about {e:,} units extra)" for e in excess]],
        "Monitor demand")
    action = np.where(high & (status != UNDER), np.char.add(action.astype(str), " - high demand, watch closely"), action)
    return pd.DataFrame({
        "Status": status, "High_Demand": high, "Cover_Days": np.round(cover, 1), "Order_Qty": order_qty,
        "Excess_Units": excess, "Priority": np.round(np.minimum(priority, 100), 1), "Action": action})


def label(status: str) -> str:
    return f"{STATUS_ICONS[status]} {status}"


# ─────────────────────────────────────────────
# How good are the recommendations? (backtest on the held-out test rows)
# ─────────────────────────────────────────────
def evaluate_recommendations(actual, pred, inventory, rules: Rules) -> dict:
    """Compare the status recommended from the predicted demand with the status that the actual sales would have given.

    The "right" status uses the same rules and the same stock, but the units that really sold (hindsight), so this
    measures how much forecast error costs in recommendations. Returns a dict with:
      n, accuracy, majority_label / majority_baseline (accuracy of always saying the most common status),
      confusion (rows = right status, columns = recommended status), per_class (precision / recall / F1 in %),
      units (replenish units recommended vs needed in hindsight, and recommended where none was needed).
    """
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    inv = np.asarray(inventory, dtype=float)
    # Hindsight uses the units that really sold, so the safety margin (a hedge against forecast error) is applied to the forecast only
    truth, made = assess(actual, inv, replace(rules, safety_margin=0.0)), assess(pred, inv, rules)
    right, said = truth["Status"].to_numpy(), made["Status"].to_numpy()
    order = [UNDER, OVER, OK]

    confusion = pd.DataFrame([[int(((right == a) & (said == p)).sum()) for p in order] for a in order], index=order, columns=order)
    confusion.index.name, confusion.columns.name = "Right status", "Recommended status"

    def ratio(num, den):                                  # in %, empty if there is nothing to divide by
        return num / den * 100 if den else np.nan
    rows = []
    for s in order:
        tp = int(confusion.loc[s, s])
        precision, recall = ratio(tp, int(confusion[s].sum())), ratio(tp, int(confusion.loc[s].sum()))
        f1 = 2 * precision * recall / (precision + recall) if precision == precision and recall == recall and precision + recall else np.nan
        rows.append({"Status": s, "Right records": int(confusion.loc[s].sum()), "Recommended records": int(confusion[s].sum()),
                     "Precision": precision, "Recall": recall, "F1": f1})
    per_class = pd.DataFrame(rows).set_index("Status")

    counts = pd.Series(right).value_counts()
    needed = right == UNDER
    units = {"needed": int(truth["Order_Qty"].to_numpy()[needed].sum()),
             "recommended_where_needed": int(made["Order_Qty"].to_numpy()[needed].sum()),
             "recommended_where_not_needed": int(made["Order_Qty"].to_numpy()[~needed].sum())}
    return {"n": len(right), "accuracy": float((right == said).mean()) if len(right) else np.nan,
            "majority_label": counts.index[0] if len(counts) else "-",
            "majority_baseline": float(counts.iloc[0] / len(right)) if len(right) else np.nan,
            "confusion": confusion, "per_class": per_class, "units": units}


# ─────────────────────────────────────────────
# Promotion advice for overstocked items (added; assess() above is unchanged)
# ─────────────────────────────────────────────
@dataclass
class PromoAdvice:
    reason: str               # "target" | "partial" | "no_effect" | "max_already"
    discount: int             # recommended discount % (the current one if no promotion helps)
    reaches_target: bool      # recommended discount brings cover down to target_days
    clears_overstock: bool    # recommended discount brings cover under the overstocking limit
    options: pd.DataFrame     # current discount first, then every higher discount level that was tested


def suggest_promotion(base_pred, inventory, current_discount, discount_levels, predict_at, rules: Rules,
                      unit_price=None) -> PromoAdvice:
    """Smallest discount whose predicted demand brings the days of cover down to `rules.target_days`.

    `predict_at(discount)` returns the model's predicted daily units at that discount (the caller keeps the model
    and the scenario, so this stays a pure function). Only discount levels above the current one that exist in the
    history are tried. If none reaches the target, the discount with the highest predicted demand is suggested
    (reason "partial"); if no level lifts demand at all, no promotion is suggested (reason "no_effect").
    """
    cur = int(current_discount)
    levels = [cur] + sorted({int(d) for d in discount_levels if int(d) > cur})
    preds = np.array([float(base_pred)] + [float(predict_at(d)) for d in levels[1:]])
    cover = float(inventory) / np.maximum(planning_demand(preds, rules), 0.5)   # same definition as assess() (with the safety margin)

    chosen, reason = 0, "max_already"
    if len(levels) > 1:
        hit = np.flatnonzero(cover[1:] <= rules.target_days)
        if hit.size:
            chosen, reason = int(hit[0]) + 1, "target"
        else:
            best = int(np.argmin(cover[1:])) + 1
            if cover[best] < cover[0] * 0.99:                       # needs a real improvement
                chosen, reason = best, "partial"
            else:
                reason = "no_effect"

    status = assess(preds, np.full(len(preds), float(inventory)), rules)["Status"].to_numpy()
    options = pd.DataFrame({
        "Discount": levels, "Predicted_Units": np.round(preds, 1), "Cover_Days": np.round(cover, 1),
        "Status": status, "Recommended": [i == chosen and chosen > 0 for i in range(len(levels))]})
    if unit_price is not None:
        options["Price_After_Discount"] = np.round(unit_price * (1 - np.array(levels) / 100), 2)
        options["Daily_Sales_Value"] = np.round(preds * options["Price_After_Discount"], 0)
    return PromoAdvice(reason, levels[chosen], reason == "target",
                       bool(cover[chosen] <= rules.overstock_days) and chosen > 0, options)


# ─────────────────────────────────────────────
# Replenishment timing for sufficient / overstocked items (added; nothing above is changed)
# ─────────────────────────────────────────────
@dataclass
class ReplenishPlan:
    days_to_limit: float      # days until stock falls to `understock_days` of cover (at the predicted daily units)
    order_day: int            # place the order this many days from the scenario date (0 = today)
    arrival_day: int          # order_day + lead time
    order_now: bool           # the lead time is longer than the time left, so the order is already due
    stockout_risk: bool       # stock would run out before the delivery arrives
    stock_at_arrival: int     # units left when the order arrives
    order_qty: int            # units to order to restore `target_days` of cover on arrival
    limit_units: float        # stock level that equals `understock_days` of cover
    projection: pd.DataFrame  # Day, Stock: expected stock day by day, including the delivery


def plan_replenishment(pred, inventory, rules: Rules, lead_time_days) -> ReplenishPlan:
    """When to place the next order so it arrives as stock reaches the understocking limit.

    Assumes demand stays at `pred` units per day plus the safety margin. Order date = (days until cover hits `understock_days`) - lead time;
    quantity = enough to bring the stock on arrival back up to `target_days` of cover.
    """
    p, inv, lead = max(float(planning_demand(pred, rules)), 0.5), float(inventory), int(lead_time_days)   # 0.5 floor as in assess()
    days_to_limit = inv / p - rules.understock_days
    days_to_order = days_to_limit - lead
    order_now = days_to_order <= 0
    order_day = 0 if order_now else int(np.floor(days_to_order))
    arrival_day = order_day + lead
    stock_at_arrival = max(inv - p * arrival_day, 0.0)
    order_qty = int(np.ceil(max(p * rules.target_days - stock_at_arrival, 0)))
    t = np.arange(int(max(arrival_day + 10, 14)) + 1)
    stock = np.where(t < arrival_day, inv - p * t, stock_at_arrival + order_qty - p * (t - arrival_day))
    projection = pd.DataFrame({"Day": t, "Stock": np.round(np.maximum(stock, 0), 1)})
    return ReplenishPlan(round(days_to_limit, 1), order_day, arrival_day, order_now, inv - p * arrival_day < 0,
                         int(round(stock_at_arrival)), order_qty, p * rules.understock_days, projection)


def plan_replenishment_seasonal(daily, inventory, rules: Rules, lead_time_days) -> ReplenishPlan:
    """Same plan as `plan_replenishment`, but demand follows a day-by-day forecast (`daily` = predicted units for day 0, 1, 2 ...)
    instead of staying flat, so a coming peak (e.g. November / December) brings the order date forward.

    The safety margin is applied to every day. Beyond the end of the forecast, demand stays at its last 14-day average."""
    d = np.maximum(planning_demand(daily, rules), 0.5)
    n = len(d)
    tail = float(d[-14:].mean())
    cum = np.concatenate([[0.0], np.cumsum(d)])                    # cum[t] = units sold during the first t days

    def used(t):                                                   # units sold in the first t days (t may be fractional)
        t = np.asarray(t, dtype=float)
        return np.interp(np.minimum(t, n), np.arange(n + 1), cum) + np.maximum(t - n, 0) * tail

    inv, lead, under = float(inventory), int(lead_time_days), rules.understock_days
    runs_out = float(np.interp(inv, cum, np.arange(n + 1))) if inv <= cum[-1] else n + (inv - cum[-1]) / tail
    days_to_limit = runs_out - under                               # day on which cover falls to `understock_days`
    days_to_order = days_to_limit - lead
    order_now = days_to_order <= 0
    order_day = 0 if order_now else int(np.floor(days_to_order))
    arrival_day = order_day + lead
    stock_at_arrival = max(inv - float(used(arrival_day)), 0.0)
    order_qty = int(np.ceil(max(float(used(arrival_day + rules.target_days) - used(arrival_day)) - stock_at_arrival, 0)))
    limit_units = float(used(arrival_day + under) - used(arrival_day))
    t = np.arange(int(max(arrival_day + 10, 14)) + 1)
    stock = np.where(t < arrival_day, inv - used(t), stock_at_arrival + order_qty - (used(t) - used(arrival_day)))
    projection = pd.DataFrame({"Day": t, "Stock": np.round(np.maximum(stock, 0), 1)})
    return ReplenishPlan(round(days_to_limit, 1), order_day, arrival_day, order_now, inv - float(used(arrival_day)) < 0,
                         int(round(stock_at_arrival)), order_qty, limit_units, projection)