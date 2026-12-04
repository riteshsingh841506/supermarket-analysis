import glob

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Supermarket Sales Analysis", layout="wide")
st.title("Supermarket Sales & Data Analysis")
NONE = "(none)"


def demo():
    r = np.random.default_rng(7)
    n = 1000
    lines = ["Health and beauty", "Electronic accessories", "Home and lifestyle",
             "Sports and travel", "Food and beverages", "Fashion accessories"]
    cogs = r.uniform(10, 100, n) * r.integers(1, 11, n)
    return pd.DataFrame({
        "Date": pd.Timestamp("2026-01-01") + pd.to_timedelta(r.integers(0, 90, n), unit="D"),
        "Branch": r.choice(["A", "B", "C"], n),
        "Product line": r.choice(lines, n),
        "Payment": r.choice(["Cash", "Credit card", "Ewallet"], n),
        "Total": cogs * 1.05, "gross income": cogs * 0.05,
        "Rating": r.uniform(4, 10, n).round(1)})


def guess(cols, words):
    for c in cols:
        if any(w in str(c).lower() for w in words):
            return c
    return NONE


st.sidebar.header("1. Data")
up = st.sidebar.file_uploader("Upload sales CSV", type="csv")
no_header = st.sidebar.checkbox("My file has no header row")
found = sorted(glob.glob("data/*.csv"))
src = up if up is not None else (found[0] if found else None)
use_demo = st.sidebar.checkbox("Use sample data", value=src is None)


def read(source):
    h = None if no_header else 0
    try:
        return pd.read_csv(source, header=h, encoding="utf-8-sig")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, header=h, encoding="latin-1")


if src is not None and not use_demo:
    df = read(src)
    if no_header:
        df.columns = [f"Column {i + 1}" for i in range(df.shape[1])]
else:
    df = demo()

with st.expander("First 5 rows of your data (check this)", expanded=False):
    st.dataframe(df.head())

cols = [NONE] + list(df.columns)
st.sidebar.header("2. Pick columns")


def pick(label, words, req=False):
    g = guess(df.columns, words)
    opts = cols[1:] if req else cols
    idx = opts.index(g) if g in opts else 0
    return st.sidebar.selectbox(label, opts, index=idx)


c_sales = pick("Sales amount (required)", ["total", "sales", "amount", "revenue", "price"], True)
c_date = pick("Date", ["date", "time", "day"])
c_prod = pick("Product / category", ["product", "category", "item", "line"])
c_br = pick("Branch / city / store", ["branch", "city", "store", "region"])
c_pay = pick("Payment method", ["payment", "pay"])
c_rate = pick("Rating", ["rating", "rate"])
c_prof = pick("Profit / gross income", ["income", "profit", "margin"])
dayfirst = st.sidebar.checkbox("Dates are day-first (31/12/2026)", value=True)

d = pd.DataFrame({"Sales": pd.to_numeric(df[c_sales].astype(str).str.replace(",", ""), errors="coerce")})
if c_date != NONE:
    d["Date"] = pd.to_datetime(df[c_date], errors="coerce", dayfirst=dayfirst)
for name, col in [("Product", c_prod), ("Branch", c_br), ("Payment", c_pay)]:
    if col != NONE:
        d[name] = df[col].astype(str)
if c_rate != NONE:
    d["Rating"] = pd.to_numeric(df[c_rate], errors="coerce")
if c_prof != NONE:
    d["Profit"] = pd.to_numeric(df[c_prof].astype(str).str.replace(",", ""), errors="coerce")
d = d.dropna(subset=["Sales"])

if d.empty:
    st.error("No numbers found in the Sales column. Pick a different column in the sidebar.")
    st.stop()

if "Branch" in d:
    sel = st.sidebar.multiselect("Filter branch", sorted(d["Branch"].unique()), sorted(d["Branch"].unique()))
    d = d[d["Branch"].isin(sel)]

k = st.columns(4)
k[0].metric("Total revenue", f"{d['Sales'].sum():,.0f}")
k[1].metric("Transactions", f"{len(d):,}")
if "Profit" in d:
    k[2].metric("Total profit", f"{d['Profit'].sum():,.0f}")
if "Rating" in d:
    k[3].metric("Avg rating", f"{d['Rating'].mean():.1f}")

L, R = st.columns(2)
if "Product" in d:
    t = d.groupby("Product")["Sales"].sum().sort_values().tail(15).reset_index()
    L.plotly_chart(px.bar(t, x="Sales", y="Product", orientation="h", title="Revenue by product"), use_container_width=True)
if "Payment" in d:
    R.plotly_chart(px.pie(d, names="Payment", values="Sales", title="Payment methods"), use_container_width=True)
if "Branch" in d:
    t = d.groupby("Branch")["Sales"].sum().reset_index()
    L.plotly_chart(px.bar(t, x="Branch", y="Sales", title="Revenue by branch"), use_container_width=True)
if "Date" in d and d["Date"].notna().any():
    dd = d.dropna(subset=["Date"])
    m = dd.groupby(dd["Date"].dt.to_period("M").astype(str))["Sales"].sum().reset_index()
    R.plotly_chart(px.line(m, x="Date", y="Sales", markers=True, title="Monthly revenue"), use_container_width=True)

    daily = dd.groupby(dd["Date"].dt.normalize())["Sales"].sum().reset_index()
    if len(daily) >= 10:
        st.subheader("Daily sales and 14-day forecast")
        daily["t"] = (daily["Date"] - daily["Date"].min()).dt.days
        mdl = LinearRegression().fit(daily[["t"]], daily["Sales"])
        fut = pd.DataFrame({"t": range(daily["t"].max() + 1, daily["t"].max() + 15)})
        fut["Date"] = daily["Date"].min() + pd.to_timedelta(fut["t"], unit="D")
        fut["Sales"] = mdl.predict(fut[["t"]])
        daily["Type"], fut["Type"] = "Actual", "Forecast"
        st.plotly_chart(px.line(pd.concat([daily, fut]), x="Date", y="Sales", color="Type"), use_container_width=True)
