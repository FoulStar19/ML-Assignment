"""Cached data loading for the dashboard (nothing is computed here beyond joins and look-up tables)."""
import numpy as np
import pandas as pd
import streamlit as st

from .config import DATE_COL, PROCESSED_FILE, STOCK_COLS, TARGET, TEST_FILE, TRAIN_FILE, get_feature_columns


def _stamp(*paths):
    """Modification times of the given files. Passed to a cached function as an argument (no leading underscore), so the cache
    refreshes whenever the pipeline rewrites a file instead of serving the old data until the app is restarted."""
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in paths)


def missing_data_files():
    return [str(p) for p in (PROCESSED_FILE, TRAIN_FILE, TEST_FILE) if not p.exists()]


@st.cache_data(show_spinner="Loading data...")
def _load_processed(stamp):
    return pd.read_csv(PROCESSED_FILE, parse_dates=[DATE_COL])


def load_processed():
    """The full processed dataset (one row per transaction, readable categories)."""
    return _load_processed(_stamp(PROCESSED_FILE))


@st.cache_data(show_spinner="Loading test period...")
def load_test(mtime):          # no leading underscore: Streamlit only hashes arguments without one, so a new file time reloads the data
    """The held-out test rows: readable details (meta), encoded model inputs (X) and the actual Units_Sold (y)."""
    test = pd.read_csv(TEST_FILE, parse_dates=[DATE_COL])
    labels = (load_processed()[["Transaction_ID", "Product_Category", "Product_Subcategory", "Store_Type"]]
              .drop_duplicates("Transaction_ID"))
    meta = test[[DATE_COL] + STOCK_COLS].merge(labels, on="Transaction_ID", how="left")
    return meta, test[get_feature_columns(test)], test[TARGET]


@st.cache_data
def _train_sales_distribution(stamp):
    return pd.read_csv(TRAIN_FILE, usecols=[TARGET])[TARGET].to_numpy()


def train_sales_distribution():
    """Units_Sold of the training period, used to decide what counts as 'high demand'."""
    return _train_sales_distribution(_stamp(TRAIN_FILE))


def lookups():
    """Options and typical values for the prediction form."""
    return _lookups(_stamp(PROCESSED_FILE))


@st.cache_data
def _lookups(stamp):
    df = load_processed()
    mode = lambda s: s.mode().iloc[0]
    return {
        "stores": sorted(df["Store_ID"].unique()),
        "store_type": df.groupby("Store_ID")["Store_Type"].agg(mode).to_dict(),
        "store_types": sorted(df["Store_Type"].unique()),
        "weather": sorted(df["Weather_Condition"].unique()),
        "discounts": sorted(int(x) for x in df["Discount_Percent"].unique()),
        "subcategories": {c: sorted(g["Product_Subcategory"].unique()) for c, g in df.groupby("Product_Category")},
        "typical": df.groupby(["Product_Category", "Product_Subcategory"]).agg(
            price=("Unit_Price", "median"), marketing=("Marketing_Spend", "median"),
            footfall=("Customer_Footfall", "median"), inventory=("Inventory_Level", "median"),
            price_gap=("Price_Gap", "median")),
        "date_min": df[DATE_COL].min().date(), "date_max": df[DATE_COL].max().date(),
    }


def products_for(category, subcategory):
    df = load_processed()
    sel = df[(df["Product_Category"] == category) & (df["Product_Subcategory"] == subcategory)]
    return sorted(sel["Product_ID"].unique())


def latest_inventory(store, product, category, subcategory):
    """Most recent recorded stock for this store / product / category (None if there is no record)."""
    df = load_processed()
    sel = df[(df["Store_ID"] == store) & (df["Product_ID"] == product)
             & (df["Product_Category"] == category) & (df["Product_Subcategory"] == subcategory)]
    if sel.empty:
        return None
    last = sel.sort_values(DATE_COL).iloc[-1]
    return int(last["Inventory_Level"]), last[DATE_COL].date()

def valid_combos():
    """Every Store / Category / Subcategory / Product combination that exists in the data (one row each)."""
    return _valid_combos(_stamp(PROCESSED_FILE))


@st.cache_data
def _valid_combos(stamp):
    df = load_processed()
    return df[["Store_ID", "Product_Category", "Product_Subcategory", "Product_ID"]].drop_duplicates()


def categories_in_store(store):
    c = valid_combos()
    return sorted(c.loc[c["Store_ID"] == store, "Product_Category"].unique())


def subcategories_in_store(store, category):
    c = valid_combos()
    return sorted(c.loc[(c["Store_ID"] == store) & (c["Product_Category"] == category), "Product_Subcategory"].unique())


def products_in_store(store, category, subcategory):
    """Products that were recorded in this store under this category and subcategory."""
    c = valid_combos()
    sel = c[(c["Store_ID"] == store) & (c["Product_Category"] == category) & (c["Product_Subcategory"] == subcategory)]
    return sorted(sel["Product_ID"].unique())


def latest_store_type(store, product, category, subcategory):
    """Store type of the most recent record for this combination (None if there is none)."""
    df = load_processed()
    sel = df[(df["Store_ID"] == store) & (df["Product_ID"] == product)
             & (df["Product_Category"] == category) & (df["Product_Subcategory"] == subcategory)]
    return None if sel.empty else sel.sort_values(DATE_COL).iloc[-1]["Store_Type"]


def seasonal_profile():
    """What the history says about each time of year, per calendar day: how often rows were holidays (smoothed over 3 days),
    and the average footfall / marketing spend (smoothed over 7 days; per-month averages are kept as a fallback).
    Used to forecast future days one by one."""
    return _seasonal_profile(_stamp(PROCESSED_FILE))


def _by_calendar_day(df, col, window):
    """Mean of `col` for every month-day of the year, smoothed over `window` days (wrapping around the year end)."""
    md = df[DATE_COL].dt.strftime("%m-%d")
    days = pd.date_range("2024-01-01", "2024-12-31").strftime("%m-%d")        # a leap year, so 02-29 has a slot
    p = df.groupby(md)[col].mean().reindex(days).interpolate().bfill().ffill()
    pad = window // 2
    wrapped = pd.concat([p.iloc[-pad:], p, p.iloc[:pad]])
    return wrapped.rolling(window, center=True).mean().iloc[pad:-pad].to_dict()


@st.cache_data
def _seasonal_profile(stamp):
    df = load_processed()
    month = df[DATE_COL].dt.month
    return {"holiday_prob": _by_calendar_day(df, "Holiday", 3),
            "footfall_by_day": _by_calendar_day(df, "Customer_Footfall", 7),
            "marketing_by_day": _by_calendar_day(df, "Marketing_Spend", 7),
            "footfall_by_month": df.groupby(month)["Customer_Footfall"].mean().to_dict(),
            "marketing_by_month": df.groupby(month)["Marketing_Spend"].mean().to_dict()}



def actual_daily_average(category, subcategory, start, n_days, window=28):
    """Real average Units_Sold per day for one category / subcategory (all stores), as a `window`-day moving average, for the
    n_days from `start`. A single store-product has about one record in the whole dataset, so a real daily line exists only for the
    subcategory as a whole. Days outside the dataset (or with no record nearby) are NaN. None if the subcategory has no records."""
    df = load_processed()
    sel = df[(df["Product_Category"] == category) & (df["Product_Subcategory"] == subcategory)]
    if sel.empty:
        return None
    start = pd.Timestamp(start)
    days = pd.date_range(start - pd.Timedelta(days=window), periods=n_days + 2 * window)
    g = sel.groupby(DATE_COL)[TARGET].agg(["sum", "count"]).reindex(days, fill_value=0)
    roll = g.rolling(window, center=True, min_periods=1).sum()
    avg = (roll["sum"] / roll["count"].replace(0, np.nan)).reindex(pd.date_range(start, periods=n_days))
    return avg.where((avg.index >= df[DATE_COL].min()) & (avg.index <= df[DATE_COL].max()))