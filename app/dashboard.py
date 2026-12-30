import os
from pathlib import Path

import mysql.connector
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide")

INK, MUTED, LINE, ACCENT = "#18213A", "#5F6B85", "#E1E5EE", "#3D4EDB"
RISK = {"High": "#C8364A", "Medium": "#B86E00", "Low": "#147D64"}

# Light theme set here, so no config.toml is needed
for option, value in {
    "base": "light",
    "primaryColor": ACCENT,
    "backgroundColor": "#F3F5F9",
    "secondaryBackgroundColor": "#FFFFFF",
    "textColor": INK,
}.items():
    st._config.set_option(f"theme.{option}", value)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {{font-family:'Manrope',sans-serif;}}
.stApp {{background:#F3F5F9; color:{INK};}}
.block-container {{max-width:1280px; padding-top:3.5rem;}}
[data-testid="stSidebar"] {{background:#FFF; border-right:1px solid {LINE};}}
.stApp h1 {{font-size:2rem; font-weight:800; letter-spacing:-.03em; padding-bottom:.2rem;}}
.stApp h3 {{font-size:1.1rem; font-weight:700; margin-top:1rem;}}
.sub {{color:{MUTED}; margin-bottom:1.5rem;}}
.panel {{background:#FFF; border:1px solid {LINE}; border-radius:16px; padding:24px 28px;}}
.lead {{font-size:1.5rem; font-weight:700; letter-spacing:-.02em;}}
.band {{display:flex; gap:3px; height:22px; margin:18px 0; border-radius:6px; overflow:hidden; background:{LINE};}}
.legend {{display:flex; flex-wrap:wrap; gap:40px;}}
.legend b {{display:block; font-size:1.6rem; font-weight:800;}}
.legend span {{color:{MUTED}; font-size:.85rem;}}
[data-testid="stMetric"] {{background:#FFF; border:1px solid {LINE}; border-radius:12px; padding:16px 20px;}}
[data-testid="stDataFrame"] {{border:1px solid {LINE}; border-radius:12px; overflow:hidden;}}
.row {{display:flex; align-items:center; gap:12px; height:32px; font-size:.85rem;}}
.row span {{width:70px; color:{MUTED};}}
.row b {{width:48px; text-align:right;}}
.track {{flex:1; height:12px; background:#EDF0F6; border-radius:4px; overflow:hidden;}}
.track div {{height:100%; background:{ACCENT};}}
.stButton button, .stDownloadButton button {{border-radius:8px; font-weight:600;}}
</style>
""", unsafe_allow_html=True)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
    )


@st.cache_data(ttl=30)
def load_predictions():
    connection = get_db_connection()
    query = """
        SELECT customerID, churn_probability, predicted_churn, risk_level, prediction_date
        FROM customer_predictions
        ORDER BY prediction_date DESC
    """
    try:
        return pd.read_sql(query, connection)
    finally:
        connection.close()


def show_table(data):
    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True,
        column_order=["customerID", "churn_percent", "risk_level", "predicted_churn", "prediction_date"],
        column_config={
            "customerID": "Customer ID",
            "churn_percent": st.column_config.ProgressColumn(
                "Churn probability", min_value=0, max_value=100, format="%.1f%%"
            ),
            "risk_level": "Risk level",
            "predicted_churn": "Predicted churn (1 = yes)",
            "prediction_date": st.column_config.DatetimeColumn("Predicted on", format="D MMM YYYY, HH:mm"),
        },
    )


def risk_summary(data):
    total = len(data)
    counts = {level: int((data["risk_level"] == level).sum()) for level in RISK}
    band = "".join(
        f'<div style="flex:{n};background:{RISK[k]}" title="{k}: {n:,}"></div>'
        for k, n in counts.items() if n
    )
    legend = "".join(
        f'<div><b style="color:{RISK[k]}">{n:,}</b><span>{k} risk, {n / total:.0%}</span></div>'
        for k, n in counts.items()
    )
    st.markdown(
        f'<div class="panel"><div class="lead">{counts["High"]:,} of {total:,} predictions are high risk</div>'
        f'<div class="band">{band}</div><div class="legend">{legend}</div></div>',
        unsafe_allow_html=True,
    )


def spread_chart(percent):
    # Count customers in ten equal groups: 0-10%, 10-20% and so on
    groups = (percent // 10).clip(0, 9).astype(int)
    counts = groups.value_counts().reindex(range(10), fill_value=0)
    largest = max(int(counts.max()), 1)
    rows = "".join(
        f'<div class="row"><span>{i * 10}–{i * 10 + 10}%</span>'
        f'<div class="track"><div style="width:{n / largest:.1%}"></div></div>'
        f'<b>{n:,}</b></div>'
        for i, n in counts.items()
    )
    st.markdown(f'<div class="panel">{rows}</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## Churn Intelligence")
    page = st.radio("Page", ["Overview", "Customer records", "Reports", "About"], label_visibility="collapsed")
    st.divider()
    risk_filter = st.multiselect("Risk level", list(RISK), default=list(RISK))
    customer_search = st.text_input("Customer ID", placeholder="Search customer")
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("Predictions from your ML model, stored in MySQL.")

st.title(page if page != "Overview" else "Customer churn overview")
st.markdown('<div class="sub">See who is likely to leave and decide whom to contact first.</div>',
            unsafe_allow_html=True)

if page != "About":
    try:
        df = load_predictions()
    except Exception as error:
        st.error("Database connection failed. Check that MySQL is running and your .env is correct.")
        st.exception(error)
        st.stop()

    if df.empty:
        st.info("No predictions yet. Submit one through your FastAPI application.")
        st.stop()

    for column in ["churn_probability", "predicted_churn"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    # Some rows are saved as 54.8 instead of 0.548, so bring them to the 0-1 scale
    df.loc[df["churn_probability"] > 1, "churn_probability"] /= 100
    df["risk_level"] = df["risk_level"].astype(str).str.title()
    df = df.dropna(subset=["churn_probability", "predicted_churn"])
    df["churn_percent"] = df["churn_probability"] * 100

    view = df[df["risk_level"].isin(risk_filter)]
    if customer_search:
        view = view[view["customerID"].astype(str).str.contains(customer_search, case=False, regex=False)]

    if view.empty:
        st.info("No records match these filters. Clear the search or add a risk level.")
        st.stop()

if page == "Overview":
    risk_summary(view)
    st.write("")

    c1, c2, c3 = st.columns(3)
    c1.metric("Average churn probability", f"{view['churn_percent'].mean():.1f}%")
    c2.metric("Predicted to churn", f"{int((view['predicted_churn'] == 1).sum()):,}")
    c3.metric("Predicted to stay", f"{int((view['predicted_churn'] == 0).sum()):,}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### Contact these customers first")
        high = view[view["risk_level"] == "High"].sort_values("churn_probability", ascending=False)
        if high.empty:
            st.info("No high-risk customers in this selection.")
        else:
            show_table(high.head(10)[["customerID", "churn_percent", "prediction_date"]])
    with right:
        st.markdown("### Spread of churn probability")
        spread_chart(view["churn_percent"])

elif page == "Customer records":
    st.caption(f"{len(view):,} records")
    show_table(view)

elif page == "Reports":
    report = view.drop(columns="churn_percent").round({"churn_probability": 4})
    st.download_button(
        "Download CSV report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_report.csv",
        mime="text/csv",
        type="primary",
    )
    st.dataframe(report, use_container_width=True, hide_index=True)

else:
    st.markdown("""
Customer Churn Intelligence is an end-to-end machine learning project that estimates churn
probability and helps businesses prioritise customer retention.

**Technology stack:** Python, Pandas, NumPy, Scikit-learn, MySQL, FastAPI, Streamlit, Plotly

**Workflow:** Customer data → Preprocessing → ML model → Prediction API → MySQL → Dashboard
""")