
import streamlit as st
import pandas as pd
import mysql.connector
import plotly.express as px
from pathlib import Path
from dotenv import load_dotenv
import os


# ==========================================
# 1. DASHBOARD CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Intelligence Dashboard")

st.write(
    "Monitor customer churn predictions, "
    "identify high-risk customers and generate reports."
)


# ==========================================
# 2. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# ==========================================
# 3. MYSQL DATABASE CONNECTION
# ==========================================

def get_db_connection():

    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )


# ==========================================
# 4. LOAD CUSTOMER PREDICTIONS FROM MYSQL
# ==========================================

@st.cache_data(ttl=30)
def load_predictions():

    connection = get_db_connection()

    query = """
    SELECT
        customerID,
        churn_probability,
        predicted_churn,
        risk_level,
        prediction_date
    FROM customer_predictions
    ORDER BY prediction_date DESC
    """

    try:

        df = pd.read_sql(query, connection)

    finally:

        connection.close()

    return df


# ==========================================
# 5. LOAD DATA AND HANDLE ERRORS
# ==========================================

try:

    df = load_predictions()

except Exception as error:

    st.error(f"Unable to load customer data: {error}")

    st.stop()


# ==========================================
# 6. HANDLE EMPTY DATABASE
# ==========================================

if df.empty:

    st.warning(
        "No customer predictions available. "
        "Submit a prediction through FastAPI first."
    )

    st.stop()


# ==========================================
# 7. CUSTOMER FILTERS
# ==========================================

st.subheader("🔍 Customer Filters")

risk_options = ["High", "Medium", "Low"]

selected_risks = st.multiselect(
    "Select Risk Levels",
    options=risk_options,
    default=risk_options
)

search_id = st.text_input(
    "Search Customer ID"
)


# ==========================================
# 8. FILTER CUSTOMER DATA
# ==========================================

filtered_df = df[
    df["risk_level"].isin(selected_risks)
].copy()

if search_id:

    filtered_df = filtered_df[
        filtered_df["customerID"].astype(str).str.contains(
            search_id,
            case=False,
            na=False
        )
    ]


# ==========================================
# 9. DISPLAY CUSTOMER METRICS
# ==========================================

st.subheader("📈 Customer Insights")

total = len(filtered_df)

high = (
    filtered_df["risk_level"] == "High"
).sum()

medium = (
    filtered_df["risk_level"] == "Medium"
).sum()

low = (
    filtered_df["risk_level"] == "Low"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Predictions",
    total
)

col2.metric(
    "High Risk",
    int(high)
)

col3.metric(
    "Medium Risk",
    int(medium)
)

col4.metric(
    "Low Risk",
    int(low)
)


# ==========================================
# 10. AVERAGE CHURN PROBABILITY
# ==========================================

if not filtered_df.empty:

    average_probability = (
        filtered_df["churn_probability"].mean() * 100
    )

    st.metric(
        "Average Churn Probability",
        f"{average_probability:.2f}%"
    )

else:

    st.metric(
        "Average Churn Probability",
        "N/A"
    )


# ==========================================
# 11. CUSTOMER RISK DISTRIBUTION
# ==========================================

st.subheader("Customer Risk Distribution")

if not filtered_df.empty:

    risk_counts = (
        filtered_df["risk_level"]
        .value_counts()
        .reindex(risk_options, fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Customer Count")
    )

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Customer Count",
        title="Customer Risk Distribution",
        hole=0.4,
        color="Risk Level",
        color_discrete_map={
            "High": "#E74C3C",
            "Medium": "#F39C12",
            "Low": "#27AE60"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:

    st.info("No customers match the selected filters.")


# ==========================================
# 12. PREDICTED CHURN DISTRIBUTION
# ==========================================

st.subheader("Predicted Churn Distribution")

if not filtered_df.empty:

    churn_counts = (
        filtered_df["predicted_churn"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .rename(index={
            0: "Not Predicted to Churn",
            1: "Predicted to Churn"
        })
        .rename_axis("Prediction")
        .reset_index(name="Customer Count")
    )

    fig = px.bar(
        churn_counts,
        x="Prediction",
        y="Customer Count",
        color="Prediction",
        title="Customer Churn Predictions"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 13. DISPLAY HIGH-RISK CUSTOMERS
# ==========================================

st.subheader("🚨 High-Risk Customers")

high_risk_customers = filtered_df[
    filtered_df["risk_level"] == "High"
]

st.dataframe(
    high_risk_customers,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# 14. DISPLAY COMPLETE CUSTOMER REPORT
# ==========================================

st.subheader("Customer Prediction Report")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# 15. DOWNLOAD CUSTOMER REPORT
# ==========================================

st.subheader("📥 Download Customer Report")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download CSV Report",
    data=csv_data,
    file_name="customer_churn_report.csv",
    mime="text/csv"
)


# ==========================================
# 16. REFRESH DASHBOARD
# ==========================================

st.divider()

if st.button("🔄 Refresh Dashboard"):

    st.cache_data.clear()

    st.rerun()


st.caption(
    "Customer Intelligence & Churn Prediction Platform | Day 15"
)
