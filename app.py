import glob
import hashlib
import hmac
import os
import time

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

# ---------- Security: roles, hashed passwords, lockout, idle timeout ----------
IDLE_SECS, MAX_FAILS, LOCK_SECS = 30 * 60, 5, 5 * 60
ROLES = ("admin", "staff", "viewer")


def make_hash(pw, salt=None):
    salt = salt or os.urandom(16).hex()
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()
    return f"pbkdf2${salt}${h}"


def check_pw(stored, pw):
    if stored.startswith("pbkdf2$"):
        try:
            _, salt, h = stored.split("$")
            return hmac.compare_digest(make_hash(pw, salt).split("$")[2], h)
        except Exception:
            return False
    return hmac.compare_digest(stored.encode(), pw.encode())


def get_users():
    try:
        raw = st.secrets["users"]
        out = {}
        for k in raw:
            v = raw[k]
            if isinstance(v, str):  # old format: name = "password"
                out[str(k)] = {"password": v, "role": "admin" if str(k).lower() == "admin" else "staff"}
            else:
                role = str(v.get("role", "staff")).lower()
                out[str(k)] = {"password": str(v["password"]), "role": role if role in ROLES else "viewer"}
        return out
    except Exception:
        return {}


@st.cache_resource
def auth_store():
    return {"fails": {}, "locks": {}, "log": []}


def now_txt():
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


if st.session_state.get("user") and time.time() - st.session_state.get("last", time.time()) > IDLE_SECS:
    st.session_state["user"] = None
    st.session_state["expired"] = True
st.session_state["last"] = time.time()

if st.session_state.get("user") is None:
    st.title("Supermarket Sales & Data Analysis")
    if st.session_state.pop("expired", False):
        st.info("You were signed out after 30 minutes of inactivity.")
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
        store, key, now = auth_store(), u.strip().lower(), time.time()
        if now < store["locks"].get(key, 0):
            mins = int((store["locks"][key] - now) // 60) + 1
            st.error(f"Too many wrong attempts. Try again in about {mins} minute(s).")
        elif u in users and check_pw(users[u]["password"], p):
            store["fails"].pop(key, None)
            store["log"].append((now_txt(), u, "success"))
            st.session_state.update(user=u, role=users[u]["role"], last=now)
            st.rerun()
        else:
            n = store["fails"].get(key, 0) + 1
            store["log"].append((now_txt(), u, "failed"))
            del store["log"][:-200]
            if n >= MAX_FAILS:
                store["locks"][key], store["fails"][key] = now + LOCK_SECS, 0
            else:
                store["fails"][key] = n
            if len(store["fails"]) > 500:
                store["fails"].clear()
            st.error("Wrong username or password")
    st.stop()

user = st.session_state["user"]
role = st.session_state.get("role", "viewer")
can_add, is_admin = role in ("admin", "staff"), role == "admin"
st.sidebar.write(f"Signed in as **{user}** ({role})")
if st.sidebar.button("Sign out"):
    st.session_state["user"] = None
    st.rerun()

if is_admin:
    with st.sidebar.expander("Admin: security tools"):
        st.caption("Make a secure (hashed) password to paste into Secrets.")
        nu = st.text_input("Username", key="hu")
        npw = st.text_input("New password", type="password", key="hp")
        nr = st.selectbox("Role", list(ROLES), key="hr")
        if nu and npw:
            st.code(f'[users."{nu}"]\npassword = "{make_hash(npw)}"\nrole = "{nr}"', language="toml")
            st.caption("Paste into Settings > Secrets in place of that user's old lines, then Save.")
        plain = [k for k, v in get_users().items() if not v["password"].startswith("pbkdf2$")]
        if plain:
            st.warning("Plain-text passwords in Secrets: " + ", ".join(plain))
        log = auth_store()["log"]
        if log:
            st.dataframe(pd.DataFrame(log[::-1][:20], columns=["Time", "User", "Result"]))

st.title("Supermarket Sales & Data Analysis")


def show(fig, key):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    fig.update_yaxes(automargin=True)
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
c_item = pick("Item / product name (for top & bottom)", ["product name", "item name", "sub-category", "sub category"])
dayfirst = st.sidebar.checkbox("Dates are day-first (31/12/2026)", value=True)

def has(src, col):
    return col != NONE and col in src.columns


def map_df(src):
    if not has(src, c_sales):
        return pd.DataFrame({"Sales": pd.Series(dtype=float)})
    out = pd.DataFrame({"Sales": pd.to_numeric(src[c_sales].astype(str).str.replace(",", ""), errors="coerce")})
    if has(src, c_date):
        out["Date"] = pd.to_datetime(src[c_date], errors="coerce", dayfirst=dayfirst)
    for name, col in [("Product", c_prod), ("Branch", c_br), ("Payment", c_pay), ("Segment", c_seg), ("Item", c_item)]:
        if has(src, col):
            out[name] = src[col].astype(str)
    if has(src, c_rate):
        out["Rating"] = pd.to_numeric(src[c_rate], errors="coerce")
    if has(src, c_prof):
        out["Profit"] = pd.to_numeric(src[c_prof].astype(str).str.replace(",", ""), errors="coerce")
    return out.dropna(subset=["Sales"])


d = map_df(df)

# ---------- Helpers for the two sections ----------
def load_rec():
    if os.path.exists(REC):
        return pd.read_csv(REC)
    return pd.DataFrame()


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
    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Trends", "Profit & mix", "Top & bottom", "Data"])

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
        key_col = "Item" if "Item" in d else ("Product" if "Product" in d else None)
        if key_col is None:
            st.info("Pick a Product / category column in the sidebar.")
        else:
            opts = ["Sales"] + (["Profit"] if "Profit" in d and d["Profit"].notna().any() else [])
            c1, c2 = st.columns(2)
            metric = c1.radio("Rank by", opts, horizontal=True, key=p + "rk")
            n = c2.slider("How many", 5, 20, 10, key=p + "rn")
            g = d.groupby(key_col)[metric].sum().sort_values()
            a, b = st.columns(2)
            with a:
                show(px.bar(g.tail(n).reset_index(), x=metric, y=key_col, orientation="h",
                            title=f"Top {n} by {metric.lower()}",
                            color_discrete_sequence=[PALETTE[0]]), p + "tb1")
            with b:
                show(px.bar(g.head(n).reset_index(), x=metric, y=key_col, orientation="h",
                            title=f"Bottom {n} by {metric.lower()}",
                            color_discrete_sequence=[PALETTE[3]]), p + "tb2")

    with t5:
        st.write(f"{len(d):,} rows")
        st.dataframe(d.head(500))
        if st.session_state.get("role") == "admin":
            st.download_button("Download data (CSV)", d.to_csv(index=False).encode("utf-8"),
                               "filtered_sales.csv", "text/csv", key=p + "dl")


# ---------- Sidebar view options ----------
if d.empty:
    st.error("No numbers found in the Sales column. Pick a different column in the sidebar.")
    st.stop()

d_full = d
rec_raw = load_rec()
rec_d = map_df(rec_raw) if not rec_raw.empty else pd.DataFrame()
st.sidebar.header("3. Filters")
inc = st.sidebar.checkbox("Include new records in Overall", value=False)
pool = pd.concat([d, rec_d], ignore_index=True) if inc and not rec_d.empty else d
for name in ("Product", "Branch", "Segment", "Item"):
    if name in pool:
        pool[name] = pool[name].fillna("Unknown").astype(str)

d_all = pool
if "Date" in pool and pool["Date"].notna().any():
    lo, hi = pool["Date"].min().date(), pool["Date"].max().date()
    rng = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
    if isinstance(rng, (tuple, list)) and len(rng) == 2 and (rng[0], rng[1]) != (lo, hi):
        d_all = d_all[(d_all["Date"] >= pd.Timestamp(rng[0])) &
                      (d_all["Date"] < pd.Timestamp(rng[1]) + pd.Timedelta(days=1))]
for label, col in [("Region / branch", "Branch"), ("Category", "Product"), ("Segment", "Segment")]:
    if col in pool and pool[col].nunique() <= 60:
        opts = sorted(pool[col].unique())
        sel = st.sidebar.multiselect(label, opts, opts)
        d_all = d_all[d_all[col].isin(sel)]

tab_all, tab_search, tab_new = st.tabs(["Overall", "Search", "New records"])

# ---------- Section 1: Overall (your uploaded data) ----------
with tab_all:
    st.caption("Analysis of your main sales file" + (" plus the new records." if inc else "."))
    render_dashboard(d_all, "a")

# ---------- Search ----------
with tab_search:
    src_name = st.radio("Search in", ["Main data", "New records"], horizontal=True)
    base = df if src_name == "Main data" else rec_raw
    q = st.text_input("Search any word (customer, product, city, order ID...)")
    if base.empty:
        st.info("Nothing to search here yet.")
    else:
        res = base
        if q.strip():
            mask = base.astype(str).apply(
                lambda col_: col_.str.contains(q.strip(), case=False, regex=False, na=False)).any(axis=1)
            res = base[mask]
        c1, c2 = st.columns(2)
        c1.metric("Matching rows", f"{len(res):,}")
        if c_sales in res.columns:
            c2.metric("Total sales of these rows",
                      f"{pd.to_numeric(res[c_sales].astype(str).str.replace(',', ''), errors='coerce').sum():,.0f}")
        st.dataframe(res.head(500))
        if len(res) > 500:
            st.caption("Showing the first 500 rows.")
        if is_admin:
            st.download_button("Download these rows (CSV)", res.to_csv(index=False).encode("utf-8"),
                               "search_results.csv", "text/csv", key="dlsearch")

# ---------- Section 2: New records (entered here) ----------
NEW_OPT = "+ Add new..."
frag = getattr(st, "fragment", None) or (lambda f: f)


def kind_of(col):
    s_ = df[col].dropna()
    name = str(col).lower()
    n, u = len(s_), s_.nunique()
    if "date" in name or pd.api.types.is_datetime64_any_dtype(s_):
        return "date"
    if pd.api.types.is_numeric_dtype(s_):
        if n and u == n and ("id" in name or "index" in name or name.endswith("no")):
            return "auto_num"
        return "int" if pd.api.types.is_integer_dtype(s_) else "float"
    if n and u > 0.3 * n and name.endswith("id"):
        return "auto_text"
    if u <= 2500 and u < 0.5 * max(n, 1):
        return "select"
    return "text"


@frag
def entry_form():
    v = st.session_state.get("form_v", 0)
    form_cols = list(df.columns)
    if len(form_cols) > 30:
        form_cols = [c for c in [c_sales, c_date, c_prod, c_br, c_pay, c_seg, c_rate, c_prof] if c != NONE]
    ui = st.columns(3)
    vals, j = {}, 0
    for col in form_cols:
        kind = kind_of(col)
        key = f"nr{v}_{col}"
        s_ = df[col].dropna()
        if kind == "auto_num":
            nxt = s_.max()
            if not rec_raw.empty and col in rec_raw:
                nxt = max(nxt, pd.to_numeric(rec_raw[col], errors="coerce").max())
            vals[col] = int(nxt) + 1
            continue
        box = ui[j % 3]
        j += 1
        with box:
            if kind == "date":
                vals[col] = st.date_input(col, pd.Timestamp.today(), key=key).strftime("%Y-%m-%d")
            elif kind == "int":
                med = s_.median() if len(s_) else 0
                dflt = 0 if col == c_sales else max(1, int(round(med))) if med == med else 0
                vals[col] = int(st.number_input(col, value=int(dflt), step=1, key=key))
            elif kind == "float":
                vals[col] = float(st.number_input(col, value=0.0, step=0.01, format="%.2f", key=key,
                                                  min_value=0.0 if col == c_sales else None))
            elif kind == "auto_text":
                vals[col] = st.text_input(col, f"NEW-{pd.Timestamp.now():%Y%m%d%H%M%S}", key=key)
            elif kind == "select":
                opts = sorted(s_.astype(str).unique()) + [NEW_OPT]
                pick_ = st.selectbox(col, opts, key=key)
                vals[col] = st.text_input(f"New {col}", key=key + "_new") if pick_ == NEW_OPT else pick_
            else:
                vals[col] = st.text_input(col, key=key)
    if st.button("Save record", type="primary", key=f"save{v}"):
        sales_val = vals.get(c_sales, 1)
        if isinstance(sales_val, (int, float)) and sales_val <= 0:
            st.error(f"Enter a value above 0 in {c_sales}.")
            return
        row = dict(vals)
        row["Entered by"] = user
        row["Entered at"] = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"
        new = pd.DataFrame([row])
        out = pd.concat([pd.read_csv(REC), new], ignore_index=True) if os.path.exists(REC) else new
        os.makedirs("records", exist_ok=True)
        out.to_csv(REC, index=False)
        st.session_state["form_v"] = v + 1
        st.session_state["flash"] = "Record saved."
        st.rerun()


with tab_new:
    msg = st.session_state.pop("flash", None)
    if msg:
        st.success(msg)
    st.subheader("Add a new record")
    st.caption("The form uses the same columns as your main data. Row ID and Order ID are filled in automatically.")
    if can_add:
        entry_form()
    else:
        st.info("Your account is view-only, so adding records is turned off.")

    st.divider()
    st.subheader("Records entered so far")
    if rec_raw.empty or rec_d.empty:
        st.info("No records yet. Save your first record above.")
    else:
        c = st.columns(4)
        c[0].metric("Records", f"{len(rec_raw):,}")
        c[1].metric("Total sales", f"{rec_d['Sales'].sum():,.0f}")
        if "Profit" in rec_d:
            c[2].metric("Total profit", f"{rec_d['Profit'].sum():,.0f}")
        if "Date" in rec_d and rec_d["Date"].notna().any():
            c[3].metric("Last entry date", str(rec_d["Date"].max().date()))
        a, b = st.columns(2)
        if "Product" in rec_d:
            with a:
                donut(rec_d, "Product", "New records: share by category", "nc1")
        if "Branch" in rec_d:
            with b:
                t = rec_d.groupby("Branch")["Sales"].sum().reset_index()
                show(px.bar(t, x="Branch", y="Sales", title="New records: sales by region",
                            color_discrete_sequence=[PALETTE[1]]), "nb1")
        if "Date" in rec_d and rec_d["Date"].notna().any():
            day = rec_d.dropna(subset=["Date"]).groupby(rec_d["Date"].dt.normalize())["Sales"].sum().reset_index()
            show(px.bar(day, x="Date", y="Sales", title="New records: daily sales",
                        color_discrete_sequence=[PALETTE[0]]), "nd1")
        st.dataframe(rec_raw.iloc[::-1])
        if is_admin:
            b1, b2 = st.columns(2)
            b1.download_button("Download records (CSV)", rec_raw.to_csv(index=False).encode("utf-8"),
                               "new_records.csv", "text/csv", key="dlrec")
            if b2.button("Undo last entry"):
                rec_raw.iloc[:-1].to_csv(REC, index=False)
                st.session_state["flash"] = "Last entry removed."
                st.rerun()
