# Supermarket Sales & Data Analysis

Python + Pandas + Plotly + scikit-learn dashboard (Streamlit).

## Run locally
1. Install Python 3.11, then: `pip install -r requirements.txt`
2. Put your dataset at `data/supermarket_sales.csv` (or upload it in the app)
3. `streamlit run app.py`

Expected columns: Invoice ID, Branch, City, Customer type, Gender, Product line,
Unit price, Quantity, Tax 5%, Total, Date, Time, Payment, cogs, gross income, Rating.

## Make it live (free)
1. Push this folder to a public GitHub repo
2. Go to share.streamlit.io, sign in with GitHub, choose the repo and `app.py`, click Deploy
