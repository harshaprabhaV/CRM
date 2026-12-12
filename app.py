
# ============================================================
# ClientIQ — Premium Customer Intelligence Dashboard
# Frontend: Streamlit
# Backend: FastAPI
# ============================================================

import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

API_URL = os.getenv(
    "CLIENTIQ_API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="ClientIQ | Intelligence Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. PROFESSIONAL UI DESIGN
# ============================================================

st.markdown("""
<style>

/* ---------- GLOBAL ---------- */

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

.stApp {
    background: #F5F7FB !important;
    color: #172033 !important;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 2.5rem 3rem 2.5rem;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background: #101828 !important;
    min-width: 260px !important;
}

[data-testid="stSidebar"] > div:first-child {
    background: #101828 !important;
}

[data-testid="stSidebar"] * {
    color: #E5EAF3 !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 14px;
    font-weight: 500;
}

[data-testid="stSidebar"] hr {
    border-color: #344054 !important;
}

/* ---------- HEADERS ---------- */

h1, h2, h3, h4 {
    color: #172033 !important;
    font-weight: 800 !important;
}

.hero {
    background: linear-gradient(115deg, #172554, #304B91);
    padding: 34px;
    border-radius: 18px;
    margin-bottom: 28px;
    box-shadow: 0 8px 25px rgba(23, 37, 84, 0.12);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 31px;
    margin: 0;
}

.hero p {
    color: #D5DDFB !important;
    font-size: 14px;
    margin-top: 10px;
    margin-bottom: 0;
}

/* ---------- METRIC CARDS ---------- */

.metric-card {
    background: #FFFFFF;
    padding: 22px;
    border: 1px solid #E8ECF3;
    border-radius: 15px;
    min-height: 125px;
    box-shadow: 0 4px 15px rgba(16,24,40,0.035);
}

.metric-label {
    color: #667085 !important;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #172033 !important;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

/* ---------- SECTION HEADINGS ---------- */

.section-title {
    color: #172033 !important;
    font-size: 19px;
    font-weight: 800;
    margin-top: 28px;
    margin-bottom: 16px;
}

/* ---------- INPUTS ---------- */

.stTextInput input {
    background: #FFFFFF !important;
    color: #172033 !important;
    border: 1px solid #D8DFEA !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder {
    color: #98A2B3 !important;
}

.stTextInput label,
.stSelectbox label {
    color: #475467 !important;
    font-weight: 600 !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #172033 !important;
    border: 1px solid #D8DFEA !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] span {
    color: #172033 !important;
}

/* ---------- TABLE ---------- */

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid #E4E9F1 !important;
    border-radius: 12px !important;
}

/* ---------- BUTTONS ---------- */

.stButton button {
    background: #405DE6 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    padding: 8px 18px;
}

.stButton button:hover {
    background: #3048C8 !important;
}

/* ---------- OTHER ---------- */

hr {
    border-color: #E4E9F1 !important;
}

[data-testid="stMetricValue"] {
    color: #172033 !important;
}

.small-muted {
    color: #667085 !important;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. API FUNCTIONS
# ============================================================

def api_get(endpoint, params=None):

    try:
        response = requests.get(
            f"{API_URL}{endpoint}",
            params=params,
            timeout=30
        )

        response.raise_for_status()
        return response.json()

    except requests.exceptions.ConnectionError:
        st.error("FastAPI server is not running.")
        st.code("uvicorn main:app --reload")
        st.stop()

    except requests.exceptions.RequestException as error:
        st.error(f"API Error: {error}")
        st.stop()


# ============================================================
# 4. REUSABLE UI COMPONENTS
# ============================================================

def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def show_table(data):

    df = pd.DataFrame(data)

    if df.empty:
        st.info("No records available.")
        return

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:15px 5px 10px 5px;">
            <h1 style="color:white !important;font-size:28px;">
                ◈ ClientIQ
            </h1>
            <p style="color:#98A2B3 !important;font-size:11px;">
                CUSTOMER INTELLIGENCE PLATFORM
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Customers",
            "Churn Intelligence",
            "Recommendations",
            "Sales Analytics"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("SYSTEM STATUS")

    st.markdown("● API-connected")

    st.markdown(
        """
        <div style="margin-top:35px;color:#98A2B3;font-size:11px;">
            ClientIQ Version 1.0<br>
            AI Customer Intelligence
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 6. DASHBOARD HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>Customer Intelligence</h1>
        <p>
        Understand customers. Predict behaviour.
        Make smarter business decisions.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 7. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    kpis = api_get("/api/dashboard/kpis")

    section("Business Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Customers",
            f"{kpis.get('total_customers', 0):,}"
        )

    with c2:
        metric_card(
            "Predicted Churn",
            f"{kpis.get('predicted_churn_customers', 0):,}"
        )

    with c3:
        metric_card(
            "Churn Rate",
            f"{kpis.get('predicted_churn_rate_percent', 0):.2f}%"
        )

    with c4:
        metric_card(
            "Historical Revenue",
            f"${kpis.get('total_historical_revenue', 0):,.0f}"
        )

    # CHARTS

    section("Customer Analytics")

    left, right = st.columns(2)

    with left:

        risk_df = pd.DataFrame({
            "Risk Level": ["High", "Medium", "Low"],
            "Customers": [
                kpis.get("high_risk_customers", 0),
                kpis.get("medium_risk_customers", 0),
                kpis.get("low_risk_customers", 0)
            ]
        })

        fig = px.bar(
            risk_df,
            x="Risk Level",
            y="Customers",
            color="Risk Level",
            title="Customer Churn Risk",
            color_discrete_map={
                "High": "#E65B65",
                "Medium": "#F2B84B",
                "Low": "#36A889"
            }
        )

        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font_color="#172033",
            showlegend=False,
            margin=dict(l=15, r=15, t=50, b=15)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        priority_df = pd.DataFrame({
            "Priority": [
                "Critical",
                "High",
                "Medium",
                "Low"
            ],
            "Customers": [
                kpis.get("critical_priority_customers", 0),
                kpis.get("high_priority_customers", 0),
                kpis.get("medium_priority_customers", 0),
                kpis.get("low_priority_customers", 0)
            ]
        })

        fig = px.pie(
            priority_df,
            names="Priority",
            values="Customers",
            hole=0.65,
            title="CRM Priority Distribution",
            color_discrete_sequence=[
                "#E65B65",
                "#F2B84B",
                "#5278C8",
                "#36A889"
            ]
        )

        fig.update_layout(
            paper_bgcolor="white",
            font_color="#172033",
            margin=dict(l=15, r=15, t=50, b=15)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # CUSTOMER PREVIEW

    section("Recent Customer Records")

    result = api_get(
        "/api/customers",
        params={"limit": 10}
    )

    show_table(result.get("customers", []))


# ============================================================
# 8. CUSTOMER EXPLORER
# ============================================================

elif page == "Customers":

    section("Customer Explorer")

    st.write(
        "Search, filter and inspect customer intelligence records."
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        search = st.text_input(
            "Search Customer ID",
            placeholder="Enter customer ID..."
        )

    with col2:

        risk = st.selectbox(
            "Churn Risk",
            ["All", "high", "medium", "low"]
        )

    params = {"limit": 500}

    if search.strip():
        params["search"] = search.strip()

    if risk != "All":
        params["risk_band"] = risk

    result = api_get(
        "/api/customers",
        params=params
    )

    customers = result.get("customers", [])

    st.markdown(
        f"**{result.get('total', 0):,} matching customers**"
    )

    show_table(customers)


# ============================================================
# 9. CHURN INTELLIGENCE
# ============================================================

elif page == "Churn Intelligence":

    section("Churn Intelligence")

    data = api_get("/api/churn/summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "Customers Scored",
            f"{data.get('customers_scored', 0):,}"
        )

    with c2:
        metric_card(
            "Predicted Churn",
            f"{data.get('predicted_churn', 0):,}"
        )

    with c3:
        metric_card(
            "Decision Threshold",
            str(data.get("threshold", "N/A"))
        )

    section("Risk Distribution")

    distribution = data.get("risk_distribution", {})

    if distribution:

        chart_df = pd.DataFrame(
            list(distribution.items()),
            columns=["Risk Level", "Customers"]
        )

        fig = px.pie(
            chart_df,
            names="Risk Level",
            values="Customers",
            hole=0.6,
            color_discrete_sequence=[
                "#E65B65",
                "#F2B84B",
                "#36A889"
            ]
        )

        fig.update_layout(
            paper_bgcolor="white",
            font_color="#172033"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.warning(
        "Churn predictions are exported model outputs. "
        "Live model inference is not enabled in this deployment."
    )


# ============================================================
# 10. PRODUCT RECOMMENDATIONS
# ============================================================

elif page == "Recommendations":

    section("Product Recommendations")

    st.write(
        "Explore the available customer-product recommendation results."
    )

    data = api_get("/api/recommendations/sample")

    show_table(data)

    st.info(
        "These are exported recommendation results, "
        "not newly generated live predictions."
    )


# ============================================================
# 11. SALES ANALYTICS
# ============================================================

elif page == "Sales Analytics":

    section("Sales Analytics")

    forecast = api_get("/api/sales/forecast")

    df = pd.DataFrame(forecast)

    if not df.empty:

        show_table(forecast)

        revenue_column = next(
            (
                col for col in df.columns
                if "forecast_revenue" in col.lower()
            ),
            None
        )

        if revenue_column:

            revenue = pd.to_numeric(
                df[revenue_column],
                errors="coerce"
            ).iloc[0]

            if pd.notna(revenue):

                metric_card(
                    "Forecast Revenue",
                    f"${revenue:,.2f}"
                )

    else:

        st.info("No sales forecast records available.")

    st.warning(
        "The sales forecast is experimental and "
        "has not been production-validated."
    )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;padding:10px;">
        <p style="color:#667085;font-size:12px;">
            ◈ ClientIQ | AI-Powered Customer Intelligence Platform
        </p>
        <p style="color:#98A2B3;font-size:11px;">
            Customer Analytics • Predictive Intelligence • Revenue Insights
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
