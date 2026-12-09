"""Rule-based inventory recommender: predicted demand vs. stock on hand. Pure functions, no Streamlit."""
import math
from dataclasses import dataclass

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


def high_demand_threshold(sales, pct=HIGH_DEMAND_PCT) -> float:
    return float(np.percentile(sales, pct))


def assess(pred, inventory, rules: Rules) -> pd.DataFrame:
    """Status, advice and priority for each (predicted units, stock) pair.

    Days of cover = stock / predicted daily units. Below `understock_days` -> understocking,
    above `overstock_days` -> overstocking, otherwise sufficient. Replenish / trim to `target_days` of cover.
    Priority (0-100): understocking 50-100 (the lower the cover, the higher), overstocking 0-50
    (the larger the excess, the higher), sufficient 0; high-demand items get +10.
    """
    pred = np.asarray(pred, dtype=float)
    inv = np.asarray(inventory, dtype=float)
    cover = inv / np.maximum(pred, 0.5)
    status = np.select([cover < rules.understock_days, cover > rules.overstock_days], [UNDER, OVER], OK)
    target_units = pred * rules.target_days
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
    cover = float(inventory) / np.maximum(preds, 0.5)               # same definition as assess()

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
    days_to_limit: float      # days until stock falls to `understock_days` of cover (at the forecast daily units)
    order_day: int            # place the order this many days from the scenario date (0 = today)
    arrival_day: int          # order_day + lead time
    order_now: bool           # the lead time is longer than the time left, so the order is already due
    stockout_risk: bool       # stock would run out before the delivery arrives
    stock_at_arrival: int     # units left when the order arrives
    order_qty: int            # units to order to restore `target_days` of cover on arrival
    limit_units: float        # stock level that equals `understock_days` of cover
    projection: pd.DataFrame  # Day, Stock: expected stock day by day, including the delivery
    expected_before_delivery: float = 0.0   # stock the forecast leaves just BEFORE the delivery is added (negative = runs out first)


def plan_replenishment_daily(daily_pred, inventory, rules: Rules, lead_time_days) -> ReplenishPlan:
    """When to place the next order so it arrives as stock reaches the understocking limit, from a forecast for every day.

    `daily_pred[t]` = predicted units on day t (day 0 = the scenario date). The understocking limit on day t is the stock
    that would cover the next `understock_days` days of forecast demand, so it moves with the forecast.
    The order is placed `lead_time_days` before the stock reaches that limit, and its size restores `target_days`
    of forecast cover on arrival. Beyond the forecast the last 30 days are repeated.
    """
    d = np.maximum(np.asarray(daily_pred, dtype=float), 0.5)                      # 0.5 floor as in assess()
    inv, lead = float(inventory), int(lead_time_days)
    U, T, n = int(rules.understock_days), int(rules.target_days), len(d)
    horizon = n + 365
    ext = np.concatenate([d, np.full(horizon + U + T + lead + 1 - n, d[-30:].mean())])
    cum = np.concatenate([[0.0], np.cumsum(ext)])                                  # cum[t] = units sold in days 0..t-1
    t_all = np.arange(horizon)
    need = cum[t_all + U] - cum[t_all]                                             # stock that covers the next U days
    stock = inv - cum[t_all]
    hit = np.flatnonzero(stock <= need)
    limit_day = max(int(hit[0]) - 1, 0) if hit.size else horizon - 1      # last whole day before the limit is crossed (rounded down to a whole day)

    days_to_order = limit_day - lead
    order_now = days_to_order <= 0
    order_day = 0 if order_now else int(days_to_order)
    arrival_day = order_day + lead
    stock_at_arrival = max(inv - cum[arrival_day], 0.0)
    order_qty = int(np.ceil(max(cum[arrival_day + T] - cum[arrival_day] - stock_at_arrival, 0)))

    t = np.arange(min(max(arrival_day + 10, 14), horizon - 1) + 1)
    after = stock_at_arrival + order_qty - (cum[t] - cum[arrival_day])
    level = np.where(t < arrival_day, inv - cum[t], after)
    projection = pd.DataFrame({"Day": t, "Stock": np.round(np.maximum(level, 0), 1),
                               "Limit": np.round(cum[t + U] - cum[t], 1)})
    return ReplenishPlan(float(limit_day), order_day, arrival_day, order_now, inv - cum[arrival_day] < 0,
                         int(round(stock_at_arrival)), order_qty, float(need[limit_day]), projection,
                         float(inv - cum[arrival_day]))


# ─────────────────────────────────────────────
# Uncertainty of the replenishment plan (a range instead of one exact date)
# ─────────────────────────────────────────────
Z80 = 1.28     # an 80% range: 10% of the time demand is above it, 10% below


def order_window(daily_pred, inventory, rules: Rules, lead_time_days, sigma, z=Z80):
    """(earliest, latest) day to place the order if demand turns out higher / lower than forecast (same 80% range)."""
    d = np.asarray(daily_pred, dtype=float)
    t = np.arange(len(d))
    step = z * float(sigma) * (np.sqrt(t + 1) - np.sqrt(t))        # extra demand on day t so the running total moves by z x sigma x sqrt(days)
    early = plan_replenishment_daily(d + step, inventory, rules, lead_time_days).order_day
    late = plan_replenishment_daily(np.maximum(d - step, 0.5), inventory, rules, lead_time_days).order_day
    return int(min(early, late)), int(max(early, late))


# ─────────────────────────────────────────────
# Stock fan and stock-out chance without simulation (the same uncertainty as order_window, written as a formula)
# ─────────────────────────────────────────────
Z50 = 0.674     # a 50% range: the middle half of the outcomes


def _normal_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2)))


def stock_fan(plan: ReplenishPlan, sigma, z80=Z80, z50=Z50) -> pd.DataFrame:
    """The plan's stock projection with ranges around it. No random numbers: the result is the same every time.

    Sales of the first t days are uncertain by about sigma x sqrt(t) (errors of different days are independent, the same
    assumption as order_window), so the stock on day t is its expected value +/- z x sigma x sqrt(t): a fan that widens with time.
    Columns added: Low / High (80% range), Low50 / High50 (50% range), Empty = chance that stock is at 0 on that day, and
    Segment (False before the delivery, True from it on). The delivery day appears twice: once just BEFORE the order is added
    (Segment False, so the line runs up to the delivery) and once with it. Stock cannot go below 0."""
    out = plan.projection.copy()
    out["Segment"] = out["Day"] >= plan.arrival_day
    raw = out["Stock"].to_numpy(dtype=float)
    arrive = out.index[out["Day"] == plan.arrival_day]
    if len(arrive):
        pre = out.loc[[arrive[0]]].copy()
        pre["Stock"] = round(max(plan.expected_before_delivery, 0.0), 1)
        pre["Segment"] = False
        raw = np.append(raw, plan.expected_before_delivery)                   # the real (possibly negative) expectation, for the chance of 0
        out = pd.concat([out, pre], ignore_index=True)
        order = np.lexsort((out["Segment"].to_numpy(), out["Day"].to_numpy()))
        out, raw = out.iloc[order].reset_index(drop=True), raw[order]
    day = out["Day"].to_numpy(dtype=float)
    spread = float(sigma) * np.sqrt(day)
    stock = out["Stock"].to_numpy(dtype=float)
    for suffix, z in (("", z80), ("50", z50)):
        out["Low" + suffix] = np.round(np.maximum(stock - z * spread, 0), 1)
        out["High" + suffix] = np.round(stock + z * spread, 1)
    safe = np.where(spread > 0, spread, 1.0)
    out["Empty"] = np.where(spread > 0, _normal_cdf(-raw / safe), (raw <= 0).astype(float))
    return out


def stockout_chance(plan: ReplenishPlan, sigma) -> float:
    """Chance that stock has run out just before the delivery arrives: P(sales over the lead period > stock), normal approximation."""
    spread = float(sigma) * math.sqrt(plan.arrival_day)
    if spread <= 0:
        return float(plan.expected_before_delivery <= 0)
    return float(_normal_cdf(-plan.expected_before_delivery / spread))


def arrival_range(plan: ReplenishPlan, sigma, z=Z80):
    """(low, high) stock just before the delivery is added, as an 80% range."""
    spread = z * float(sigma) * math.sqrt(plan.arrival_day)
    e = plan.expected_before_delivery
    return int(round(max(e - spread, 0))), int(round(max(e + spread, 0)))


def cover_in_days(daily_pred, days, stock) -> np.ndarray:
    """Days of forecast demand that `stock` lasts when held at the start of each day in `days` (forward-looking days of cover).

    Same idea as the reorder floor, so stock equal to the floor is exactly `understock_days` of cover.
    Beyond the forecast the last 30 days are repeated."""
    d = np.maximum(np.asarray(daily_pred, dtype=float), 0.5)
    cum = np.concatenate([[0.0], np.cumsum(np.concatenate([d, np.full(1000, d[-30:].mean())]))])
    days = np.asarray(days, dtype=int)
    reach = cum[days] + np.maximum(np.asarray(stock, dtype=float), 0)
    return np.round(np.interp(reach, cum, np.arange(len(cum))) - days, 1)


# ─────────────────────────────────────────────
# The plan played forward with random sales (so the chart can show a spread, not one straight line)
# ─────────────────────────────────────────────
@dataclass
class StockSimulation:
    bands: pd.DataFrame       # Day, Low, High (middle 80% of runs), Low50, High50 (middle 50%): stock, delivery included
    paths: pd.DataFrame       # Day, Path, Stock, Segment: a few individual runs, drawn thin so the day-to-day wobble is visible.
                              # Segment is False before the delivery, True from it on; the delivery day appears twice (just before the
                              # order is added, and with it), so a drawn line runs up to the delivery and then jumps
    p_stockout: float         # share of runs where stock hit 0 before the delivery arrived
    arrival_low: int          # stock left just BEFORE the delivery is added: 10th and 90th percentile of the runs
    arrival_high: int
    n_runs: int


def simulate_stock(daily_pred, inventory, plan: ReplenishPlan, sigma, n_runs=500, n_show=5, seed=0) -> StockSimulation:
    """Play `plan` forward `n_runs` times with random daily sales instead of the forecast repeated exactly.

    Each day's sales are drawn from a gamma distribution whose mean is that day's forecast and whose spread is `sigma`
    (the model's test RMSE): never negative, and skewed like real sales (many ordinary days, a few big ones).
    Stock cannot go below 0 (a sale that cannot be filled is lost), and `plan.order_qty` is added on `plan.arrival_day`.
    Days are independent; the rest of the plan (order day, quantity) is the one already computed."""
    days = plan.projection["Day"].to_numpy(dtype=int)
    n = int(days.max())                                                        # stock is shown for days 0..n
    d = np.maximum(np.asarray(daily_pred, dtype=float), 0.5)                   # 0.5 floor as in assess()
    mean = np.concatenate([d, np.full(max(n - len(d), 0), d[-30:].mean())])[:n]   # beyond the forecast: last 30 days repeated
    sigma = max(float(sigma), 1e-6)
    rng = np.random.default_rng(seed)
    sales = np.rint(rng.gamma(mean ** 2 / sigma ** 2, sigma ** 2 / mean, size=(n_runs, n)))   # whole units
    stock = np.empty((n_runs, n + 1))
    stock[:, 0] = float(inventory)
    before = stock[:, min(plan.arrival_day, n)].copy()
    for t in range(n + 1):
        if t == plan.arrival_day:
            before = stock[:, t].copy()                                        # what is left when the truck arrives
            stock[:, t] += plan.order_qty
        if t < n:
            stock[:, t + 1] = np.maximum(stock[:, t] - sales[:, t], 0)
    p10, p25, p75, p90 = np.percentile(stock, [10, 25, 75, 90], axis=0)
    bands = pd.DataFrame({"Day": days, "Low": np.round(p10[days], 1), "High": np.round(p90[days], 1),
                          "Low50": np.round(p25[days], 1), "High50": np.round(p75[days], 1)})
    show = min(n_show, n_runs)
    paths = pd.DataFrame({"Day": np.tile(days, show), "Path": np.repeat(np.arange(1, show + 1), len(days)),
                          "Stock": stock[:show][:, days].ravel(), "Segment": np.tile(days >= plan.arrival_day, show)})
    if plan.arrival_day in days:                                               # the stock just before the delivery, so the line is not cut
        pre = pd.DataFrame({"Day": plan.arrival_day, "Path": np.arange(1, show + 1), "Stock": before[:show], "Segment": False})
        paths = (pd.concat([paths, pre], ignore_index=True)
                 .sort_values(["Path", "Day", "Segment"], kind="stable").reset_index(drop=True))
    return StockSimulation(bands, paths, float(np.mean(before <= 0)), int(round(np.percentile(before, 10))),
                           int(round(np.percentile(before, 90))), n_runs)