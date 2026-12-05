import glob
import hmac
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Supermarket Sales Analysis", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"]{background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.25);
border-radius:12px;padding:14px 16px}
[data-testid="stMetricValue"]{font-size:1.6rem;font-weight:700}
.block-container{padding-top:2rem}
</style>
""", unsafe_allow_html=True)
PALETTE = ["#0f766e", "#d9892b", "#6d5bd0", "#c2410c", "#2b6cb0", "#be185d", "#65a30d", "#64748b"]
NONE = "(none)"
REC = "records/daily_records.csv"
REC_COLS = ["Date", "Region", "Category", "Sales", "Profit", "Entered by"]

# ---------- Sign in ----------
def get_users():
    try:
        return {str(k): str(v) for k, v in st.secrets["users"].items()}
    except Exception:
        return {}


if st.session_state.get("user") is None:
    st.title("Supermarket Sales & Data Analysis")
    users = get_users()
    if not users:
        st.error("No users set up yet. Add a [users] section in Secrets (see README).")
        st.stop()
    with st.form("login"):
        st.subheader("Sign in")
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        go = st.form_submit_button("Sign in")
    if go:
        if u in users and hmac.compare_digest(users[u].encode(), p.encode()):
            st.session_state["user"] = u
            st.rerun()
        else:
            st.error("Wrong username or password")
    st.stop()

user = st.session_state["user"]
st.sidebar.write(f"Signed in as **{user}**")
if st.sidebar.button("Sign out"):
    st.session_state["user"] = None
    st.rerun()

st.title("Supermarket Sales & Data Analysis")


def show(fig, key):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def top_n(series, n=7):
    s_ = series.sort_values(ascending=False)
    if len(s_) > n:
        s_ = pd.concat([s_.head(n), pd.Series({"Other": s_.iloc[n:].sum()})])
    return s_.reset_index().set_axis(["Name", "Sales"], axis=1)


def donut(d_, col, title, key):
    t = top_n(d_.groupby(col)["Sales"].sum())
    show(px.pie(t, names="Name", values="Sales", hole=0.5, title=title,
                color_discrete_sequence=PALETTE), key)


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
found = sorted(glob.glob("data/*.csv") + glob.glob("*.csv"))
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
c_seg = pick("Segment / customer type", ["segment", "customer type", "ship mode", "gender"])
dayfirst = st.sidebar.checkbox("Dates are day-first (31/12/2026)", value=True)

d = pd.DataFrame({"Sales": pd.to_numeric(df[c_sales].astype(str).str.replace(",", ""), errors="coerce")})
if c_date != NONE:
    d["Date"] = pd.to_datetime(df[c_date], errors="coerce", dayfirst=dayfirst)
for name, col in [("Product", c_prod), ("Branch", c_br), ("Payment", c_pay), ("Segment", c_seg)]:
    if col != NONE:
        d[name] = df[col].astype(str)
if c_rate != NONE:
    d["Rating"] = pd.to_numeric(df[c_rate], errors="coerce")
if c_prof != NONE:
    d["Profit"] = pd.to_numeric(df[c_prof].astype(str).str.replace(",", ""), errors="coerce")
d = d.dropna(subset=["Sales"])

# ---------- Helpers for the two sections ----------
def rec_to_d(rec):
    return pd.DataFrame({"Sales": rec["Sales"], "Date": rec["Date"],
                         "Product": rec["Category"].astype(str),
                         "Branch": rec["Region"].astype(str), "Profit": rec["Profit"]})


def load_rec():
    if os.path.exists(REC):
        return pd.read_csv(REC, parse_dates=["Date"])
    return pd.DataFrame(columns=REC_COLS)


def kpis(d):
    tot = d["Sales"].sum()
    has_p = "Profit" in d and d["Profit"].notna().any()
    prof = d["Profit"].sum() if has_p else None
    k = st.columns(6)
    k[0].metric("Total revenue", f"{tot:,.0f}")
    k[1].metric("Transactions", f"{len(d):,}")
    k[2].metric("Avg order value", f"{d['Sales'].mean():,.1f}")
    if has_p:
        k[3].metric("Total profit", f"{prof:,.0f}")
        k[4].metric("Profit margin", f"{prof / tot * 100:.1f}%" if tot else "n/a")
    if "Rating" in d:
        k[5].metric("Avg rating", f"{d['Rating'].mean():.1f}")


def render_dashboard(d, p):
    if d.empty:
        st.info("No rows to show.")
        return
    kpis(d)
    t1, t2, t3, t4 = st.tabs(["Overview", "Trends", "Profit & mix", "Data"])

    with t1:
        a, b = st.columns(2)
        if "Product" in d:
            with a:
                donut(d, "Product", "Revenue share by category", p + "p1")
            t = d.groupby("Product")["Sales"].sum().sort_values().tail(10).reset_index()
            with b:
                show(px.bar(t, x="Sales", y="Product", orientation="h", title="Top 10 by revenue",
                            color_discrete_sequence=[PALETTE[0]]), p + "b1")
        a, b = st.columns(2)
        if "Branch" in d:
            with a:
                donut(d, "Branch", "Revenue share by region", p + "p2")
        other = "Segment" if "Segment" in d else (
            "Payment" if "Payment" in d and d["Payment"].notna().any() else None)
        if other:
            with b:
                donut(d.dropna(subset=[other]), other, f"Revenue share by {other.lower()}", p + "p3")

    with t2:
        if "Date" in d and d["Date"].notna().any():
            dd = d.dropna(subset=["Date"])
            m = dd.groupby(dd["Date"].dt.to_period("M").astype(str))["Sales"].sum().reset_index()
            show(px.area(m, x="Date", y="Sales", markers=True, title="Monthly revenue",
                         color_discrete_sequence=[PALETTE[0]]), p + "t1")
            a, b = st.columns(2)
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            w = dd.groupby(dd["Date"].dt.day_name())["Sales"].sum().reindex(order).reset_index()
            w.columns = ["Day", "Sales"]
            with a:
                show(px.bar(w, x="Day", y="Sales", title="Revenue by weekday",
                            color_discrete_sequence=[PALETTE[1]]), p + "t2")
            y = dd.groupby(dd["Date"].dt.year.astype(str))["Sales"].sum().reset_index()
            y.columns = ["Year", "Sales"]
            with b:
                show(px.bar(y, x="Year", y="Sales", title="Revenue by year",
                            color_discrete_sequence=[PALETTE[2]]), p + "t3")
            daily = dd.groupby(dd["Date"].dt.normalize())["Sales"].sum().reset_index()
            if len(daily) >= 10:
                daily["t"] = (daily["Date"] - daily["Date"].min()).dt.days
                mdl = LinearRegression().fit(daily[["t"]], daily["Sales"])
                fut = pd.DataFrame({"t": range(daily["t"].max() + 1, daily["t"].max() + 15)})
                fut["Date"] = daily["Date"].min() + pd.to_timedelta(fut["t"], unit="D")
                fut["Sales"] = mdl.predict(fut[["t"]])
                daily["Type"], fut["Type"] = "Actual", "Forecast"
                show(px.line(pd.concat([daily, fut]), x="Date", y="Sales", color="Type",
                             title="Daily sales and 14-day forecast",
                             color_discrete_sequence=PALETTE), p + "t4")
        else:
            st.info("Pick a Date column in the sidebar to see trends.")

    with t3:
        if "Profit" in d and d["Profit"].notna().any():
            a, b = st.columns(2)
            if "Product" in d:
                t = d.groupby("Product")["Profit"].sum().sort_values().tail(12).reset_index()
                with a:
                    show(px.bar(t, x="Profit", y="Product", orientation="h", title="Profit by category",
                                color="Profit", color_continuous_scale=["#c2410c", "#d9892b", "#0f766e"]),
                         p + "m1")
            if "Branch" in d:
                t = d.groupby("Branch")["Profit"].sum().reset_index()
                with b:
                    show(px.bar(t, x="Branch", y="Profit", title="Profit by region",
                                color_discrete_sequence=[PALETTE[2]]), p + "m2")
            sm = d.sample(min(len(d), 2000), random_state=1)
            show(px.scatter(sm, x="Sales", y="Profit", opacity=0.6,
                            color="Branch" if "Branch" in d else None,
                            title="Sales vs profit (sample of up to 2,000)",
                            color_discrete_sequence=PALETTE), p + "m3")
        else:
            st.info("Pick a Profit column in the sidebar to see profit charts.")
        if "Branch" in d and "Product" in d and d["Product"].nunique() <= 30:
            show(px.treemap(d, path=["Branch", "Product"], values="Sales",
                            title="Revenue map: region > category",
                            color_discrete_sequence=PALETTE), p + "m4")

    with t4:
        st.write(f"{len(d):,} rows")
        st.dataframe(d.head(500))
        st.download_button("Download data (CSV)", d.to_csv(index=False).encode("utf-8"),
                           "filtered_sales.csv", "text/csv", key=p + "dl")


# ---------- Sidebar view options ----------
if d.empty:
    st.error("No numbers found in the Sales column. Pick a different column in the sidebar.")
    st.stop()

d_full = d
st.sidebar.header("3. View")
if "Branch" in d:
    sel = st.sidebar.multiselect("Filter branch", sorted(d["Branch"].unique()), sorted(d["Branch"].unique()))
    d = d[d["Branch"].isin(sel)]
inc = st.sidebar.checkbox("Include new records in Overall", value=False)

rec = load_rec()
d_all = d
if inc and not rec.empty:
    d_all = pd.concat([d, rec_to_d(rec)], ignore_index=True)
    for name in ("Product", "Branch", "Segment"):
        if name in d_all:
            d_all[name] = d_all[name].fillna("Unknown").astype(str)

tab_all, tab_new = st.tabs(["Overall", "New records"])

# ---------- Section 1: Overall (your uploaded data) ----------
with tab_all:
    st.caption("Analysis of your main sales file" + (" plus the new records." if inc else "."))
    render_dashboard(d_all, "a")

# ---------- Section 2: New records (entered here) ----------
with tab_new:
    msg = st.session_state.pop("flash", None)
    if msg:
        st.success(msg)
    st.subheader("Add a new record")
    cats = sorted(d_full["Product"].unique()) if "Product" in d_full else []
    regs = sorted(d_full["Branch"].unique()) if "Branch" in d_full else []
    with st.form("add", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        dt = c1.date_input("Date", pd.Timestamp.today())
        cat = c2.selectbox("Category", cats + ["Other"])
        cat_new = c2.text_input("New category (optional)")
        reg = c3.selectbox("Region / branch", regs + ["Other"])
        reg_new = c3.text_input("New region (optional)")
        c4, c5 = st.columns(2)
        sales_in = c4.number_input("Sales amount", min_value=0.0, step=1.0)
        profit_in = c5.number_input("Profit", step=1.0)
        saved = st.form_submit_button("Save record")
    if saved:
        if sales_in <= 0:
            st.error("Enter a sales amount above 0.")
        else:
            row = {"Date": pd.Timestamp(dt), "Region": reg_new.strip() or reg,
                   "Category": cat_new.strip() or cat, "Sales": sales_in,
                   "Profit": profit_in, "Entered by": user}
            os.makedirs("records", exist_ok=True)
            pd.DataFrame([row], columns=REC_COLS).to_csv(
                REC, mode="a", header=not os.path.exists(REC), index=False)
            st.session_state["flash"] = "Record saved."
            st.rerun()

    st.divider()
    st.subheader("Records entered so far")
    if rec.empty:
        st.info("No records yet. Save your first record above.")
    else:
        r = rec_to_d(rec)
        c = st.columns(4)
        c[0].metric("Records", f"{len(rec):,}")
        c[1].metric("Total sales", f"{rec['Sales'].sum():,.0f}")
        c[2].metric("Total profit", f"{rec['Profit'].sum():,.0f}")
        last = rec["Date"].max()
        c[3].metric("Last entry date", str(last.date()) if pd.notna(last) else "n/a")
        a, b = st.columns(2)
        with a:
            donut(r, "Product", "New records: share by category", "nc1")
        with b:
            t = r.groupby("Branch")["Sales"].sum().reset_index()
            show(px.bar(t, x="Branch", y="Sales", title="New records: sales by region",
                        color_discrete_sequence=[PALETTE[1]]), "nb1")
        day = r.dropna(subset=["Date"]).groupby(r["Date"].dt.normalize())["Sales"].sum().reset_index()
        if not day.empty:
            show(px.bar(day, x="Date", y="Sales", title="New records: daily sales",
                        color_discrete_sequence=[PALETTE[0]]), "nd1")
        st.dataframe(rec.sort_values("Date", ascending=False))
        b1, b2 = st.columns(2)
        b1.download_button("Download records (CSV)", rec.to_csv(index=False).encode("utf-8"),
                           "daily_records.csv", "text/csv", key="dlrec")
        if b2.button("Undo last entry"):
            rec.iloc[:-1].to_csv(REC, index=False)
            st.session_state["flash"] = "Last entry removed."
            st.rerun()
