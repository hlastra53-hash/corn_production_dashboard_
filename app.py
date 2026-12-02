import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Corn Production Decision Support Dashboard",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background: #f6f9f6; }
section[data-testid="stSidebar"] { background: #123d2b; }
section[data-testid="stSidebar"] * { color: #ffffff !important; }
h1, h2, h3 { color: #174b31; }
div[data-testid="stMetric"] {
    background: white; padding: 14px; border-radius: 12px;
    border: 1px solid #e0e9e1;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# DEMO LOGIN
# ---------------------------------------------------------
def login_screen():
    st.title("🌽 Corn Production Dashboard")
    st.subheader("Sign in to continue")
    st.caption("Academic demonstration login. Configure your own credentials before public deployment.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", use_container_width=True)
    if submitted:
        expected_user = st.secrets.get("APP_USERNAME", "admin")
        expected_password = st.secrets.get("APP_PASSWORD", "corn1234")
        if username == expected_user and password == expected_password:
            st.session_state["authenticated"] = True
            st.session_state["username"] = username
            st.rerun()
        else:
            st.error("Incorrect username or password.")
    st.info("Demo credentials if no Streamlit secrets are configured: username `admin`, password `corn1234`.")
    st.caption("This demonstration login is not production-grade authentication.")

if not st.session_state.get("authenticated", False):
    login_screen()
    st.stop()

# ---------------------------------------------------------
# DATA LOADING AND PREPARATION
# ---------------------------------------------------------
@st.cache_data
def prepare_data(raw):
    df = raw.copy()
    df.columns = [str(c).strip().replace("\\ufeff", "") for c in df.columns]
    required = ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {missing}. Expected: {', '.join(required)}"
        )

    df["Province"] = df["Province"].astype(str).str.strip()
    df["Croptype"] = df["Croptype"].astype(str).str.strip()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    q = df["Quarter"].astype(str).str.strip().str.upper()
    df["Quarter"] = pd.to_numeric(q.str.extract(r"([1-4])", expand=False), errors="coerce")
    df["Production_MT"] = pd.to_numeric(df["Production_MT"], errors="coerce")
    df = df.dropna(subset=["Year", "Quarter", "Production_MT"]).copy()
    if df.empty:
        raise ValueError("No valid records remain after converting Year, Quarter, and Production_MT.")
    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)
    df = df[df["Quarter"].between(1, 4)].copy()
    df["Croptype"] = df["Croptype"].replace({"Corn": "Total Corn"})
    month_map = {1: 1, 2: 4, 3: 7, 4: 10}
    df["Date"] = pd.to_datetime({
        "year": df["Year"],
        "month": df["Quarter"].map(month_map),
        "day": 1
    })
    df["Period"] = df["Year"].astype(str) + " Q" + df["Quarter"].astype(str)
    df = df.sort_values(["Croptype", "Date"]).reset_index(drop=True)
    return df

def read_uploaded_file(upload):
    if upload is None:
        return None
    try:
        return pd.read_csv(upload, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        upload.seek(0)
        return pd.read_csv(upload, encoding="utf-8-sig")

def get_data():
    uploaded = st.sidebar.file_uploader(
        "Upload PSA cleaned CSV (optional)",
        type=["csv"],
        help="Expected columns: Province, Croptype, Year, Quarter, Production_MT"
    )
    if uploaded is not None:
        return prepare_data(read_uploaded_file(uploaded))
    path = "clean_corn_agusan_del_sur_2010_2025.csv"
    if os.path.exists(path):
        raw = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        return prepare_data(raw)
    st.warning("The dataset CSV was not found in the app folder. Upload your cleaned CSV using the sidebar.")
    st.stop()

import os
try:
    df = get_data()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

# ---------------------------------------------------------
# SIDEBAR / USER PROFILE
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("# 🌽 Corn Production")
    st.caption("Agusan del Sur | 2010–2025")
    st.markdown("---")
    st.markdown("### 👤 User Profile")
    st.write(f"**{st.session_state.get('username', 'Analyst')}**")
    st.caption("Role: Dashboard Analyst")
    if st.button("Log out", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state.pop("username", None)
        st.rerun()
    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "Data Exploration",
            "Forecasting Analysis",
            "Anomaly Detection",
            "Insights & Decision Support",
            "Reports"
        ]
    )
    st.markdown("---")
    crop_options = sorted(df["Croptype"].dropna().unique().tolist())
    selected_crop = st.selectbox("Corn category", crop_options, index=0)
    min_year, max_year = int(df["Year"].min()), int(df["Year"].max())
    if min_year == max_year:
        year_range = (min_year, max_year)
    else:
        year_range = st.slider("Year range", min_year, max_year, (min_year, max_year))
    selected_quarters = st.multiselect(
        "Quarter",
        [1, 2, 3, 4],
        default=[1, 2, 3, 4],
        format_func=lambda q: f"Q{q}"
    )
    if not selected_quarters:
        selected_quarters = [1, 2, 3, 4]

filtered = df[
    (df["Croptype"] == selected_crop)
    & (df["Year"].between(year_range[0], year_range[1]))
    & (df["Quarter"].isin(selected_quarters))
].copy()

st.title("Corn Production Decision Support Dashboard")
st.caption("Time-Series Forecasting and Anomaly Detection in Agusan del Sur")
st.markdown("---")

# ---------------------------------------------------------
# FORECAST AND ANOMALY FUNCTIONS
# ---------------------------------------------------------
def forecast_analysis(series):
    series = series.dropna().astype(float)
    if len(series) < 16:
        raise ValueError("At least 16 quarterly observations are recommended for the current train/test evaluation.")
    train, test = series.iloc[:-8], series.iloc[-8:]
    baseline_pred = np.tile(train.iloc[-4:].to_numpy(), 2)[:len(test)]
    baseline_mae = mean_absolute_error(test, baseline_pred)
    baseline_rmse = np.sqrt(mean_squared_error(test, baseline_pred))
    scale = np.mean(np.abs(train.iloc[4:].to_numpy() - train.iloc[:-4].to_numpy()))
    baseline_mase = baseline_mae / scale if scale else np.nan
    results = {"Seasonal Naive": {"MAE": baseline_mae, "RMSE": baseline_rmse, "MASE": baseline_mase}}
    best_name, best_mae = "Seasonal Naive", baseline_mae
    try:
        fitted = ExponentialSmoothing(
            train, trend="add", seasonal="add", seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)
        pred = fitted.forecast(len(test))
        mae = mean_absolute_error(test, pred)
        rmse = np.sqrt(mean_squared_error(test, pred))
        mase = mae / scale if scale else np.nan
        results["Holt-Winters"] = {"MAE": mae, "RMSE": rmse, "MASE": mase}
        if mae < best_mae:
            best_name, best_mae = "Holt-Winters", mae
    except Exception:
        pass

    if best_name == "Holt-Winters":
        final_fit = ExponentialSmoothing(
            series, trend="add", seasonal="add", seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)
        future = final_fit.forecast(4)
    else:
        future = pd.Series(series.iloc[-4:].to_numpy())
    return results, best_name, np.maximum(np.asarray(future, dtype=float), 0)

def anomaly_analysis(series):
    series = series.dropna().astype(float)
    if len(series) < 12:
        raise ValueError("At least 12 quarterly observations are needed for seasonal anomaly analysis.")
    fitted = STL(series, period=4, robust=True).fit()
    residual = fitted.resid
    median = np.median(residual)
    mad = np.median(np.abs(residual - median))
    score = (0.6745 * (residual - median) / mad) if mad else pd.Series(np.zeros(len(residual)), index=residual.index)
    out = pd.DataFrame({
        "Date": series.index,
        "Production_MT": series.values,
        "Residual": np.asarray(residual),
        "Modified Z-Score": np.asarray(score),
        "Potential Anomaly": np.abs(np.asarray(score)) > 3.5
    })
    return out

def quarterly_series(category):
    sub = df[df["Croptype"] == category].sort_values("Date")
    series = sub.set_index("Date")["Production_MT"].asfreq("QS")
    if series.isna().any():
        series = series.interpolate(limit_direction="both")
    return series

# ---------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------
if page == "Dashboard Overview":
    st.subheader("Dashboard Overview")
    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        total = filtered["Production_MT"].sum()
        avg = filtered["Production_MT"].mean()
        peak = filtered.loc[filtered["Production_MT"].idxmax()]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected production total", f"{total:,.2f} MT")
        c2.metric("Average per selected quarter", f"{avg:,.2f} MT")
        c3.metric("Records displayed", f"{len(filtered):,}")
        c4.metric("Peak selected period", f"{int(peak['Year'])} Q{int(peak['Quarter'])}")
    st.markdown("#### Historical production trends by corn category")
    trend = df[df["Year"].between(year_range[0], year_range[1])]
    if selected_quarters:
        trend = trend[trend["Quarter"].isin(selected_quarters)]
    annual = trend.groupby(["Year", "Croptype"], as_index=False)["Production_MT"].sum()
    fig = px.line(annual, x="Year", y="Production_MT", color="Croptype", markers=True)
    fig.update_layout(xaxis_title="Year", yaxis_title="Production (Metric Tons)", legend_title="Corn category")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Average production by quarter")
    qdata = trend.groupby("Quarter", as_index=False)["Production_MT"].mean()
    qdata["Quarter"] = qdata["Quarter"].map(lambda x: f"Q{x}")
    qfig = px.bar(qdata, x="Quarter", y="Production_MT")
    qfig.update_layout(xaxis_title="Quarter", yaxis_title="Average production (Metric Tons)")
    st.plotly_chart(qfig, use_container_width=True)
    st.caption("All displayed values are calculated from the loaded dataset and current filters.")

# ---------------------------------------------------------
# PAGE 2: DATA EXPLORATION
# ---------------------------------------------------------
elif page == "Data Exploration":
    st.subheader("Data Exploration")
    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        annual = filtered.groupby("Year", as_index=False)["Production_MT"].sum()
        fig = px.bar(annual, x="Year", y="Production_MT", title=f"Annual {selected_crop} production")
        st.plotly_chart(fig, use_container_width=True)
        qdata = filtered.groupby("Quarter", as_index=False)["Production_MT"].mean()
        qdata["Quarter"] = qdata["Quarter"].map(lambda x: f"Q{x}")
        figq = px.bar(qdata, x="Quarter", y="Production_MT", title="Average production by quarter")
        st.plotly_chart(figq, use_container_width=True)
        st.markdown("#### Dataset records")
        view = filtered[["Province", "Croptype", "Year", "Quarter", "Production_MT"]]
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("Download filtered CSV", view.to_csv(index=False).encode("utf-8"),
                           "filtered_corn_production.csv", "text/csv")

# ---------------------------------------------------------
# PAGE 3: FORECASTING
# ---------------------------------------------------------
elif page == "Forecasting Analysis":
    st.subheader("Forecasting Analysis")
    st.info("The model is evaluated on the last eight observed quarters, then the selected model is refitted to estimate the next four quarters.")
    try:
        series = quarterly_series(selected_crop)
        results, best_model, future = forecast_analysis(series)
        metrics = pd.DataFrame(results).T
        st.markdown("#### Forecasting model evaluation")
        st.dataframe(metrics.round(3), use_container_width=True)
        st.success(f"Lowest validation MAE: {best_model}")
        future_dates = pd.date_range(series.index[-1] + pd.offsets.QuarterBegin(), periods=4, freq="QS")
        forecast_df = pd.DataFrame({
            "Period": [f"{d.year} Q{d.quarter}" for d in future_dates],
            "Forecasted Production (MT)": future
        })
        st.markdown("#### Next four quarters")
        st.dataframe(forecast_df.round(2), use_container_width=True, hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name="Historical"))
        fig.add_trace(go.Scatter(x=future_dates, y=future, mode="lines+markers", name="Forecast", line=dict(dash="dash")))
        fig.update_layout(xaxis_title="Quarter", yaxis_title="Production (Metric Tons)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("MAE = Mean Absolute Error; RMSE = Root Mean Squared Error; MASE = Mean Absolute Scaled Error.")
    except Exception as exc:
        st.error(f"Forecasting analysis could not be completed: {exc}")

# ---------------------------------------------------------
# PAGE 4: ANOMALY DETECTION
# ---------------------------------------------------------
elif page == "Anomaly Detection":
    st.subheader("Anomaly Detection")
    st.info("Potential anomalies are observations that differ from the estimated seasonal pattern. They are indicators for review, not explanations of the cause.")
    try:
        series = quarterly_series(selected_crop)
        anomalies = anomaly_analysis(series)
        flagged = anomalies[anomalies["Potential Anomaly"]]
        a, b = st.columns(2)
        a.metric("Observations analyzed", len(anomalies))
        b.metric("Potential anomalies", len(flagged))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=anomalies["Date"], y=anomalies["Production_MT"], mode="lines", name="Production"))
        fig.add_trace(go.Scatter(x=flagged["Date"], y=flagged["Production_MT"], mode="markers",
                                 marker=dict(size=11, symbol="x"), name="Potential anomaly"))
        fig.update_layout(xaxis_title="Quarter", yaxis_title="Production (Metric Tons)")
        st.plotly_chart(fig, use_container_width=True)
        if flagged.empty:
            st.success("No potential anomalies were flagged using the selected threshold.")
        else:
            st.markdown("#### Observations flagged for further review")
            st.dataframe(flagged.round(3), use_container_width=True, hide_index=True)
        st.caption("Method: STL seasonal decomposition (period 4) and modified z-score threshold greater than 3.5.")
    except Exception as exc:
        st.error(f"Anomaly detection could not be completed: {exc}")

# ---------------------------------------------------------
# PAGE 5: INSIGHTS / DECISION SUPPORT
# ---------------------------------------------------------
elif page == "Insights & Decision Support":
    st.subheader("Insights & Decision Support")
    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        annual = filtered.groupby("Year")["Production_MT"].sum()
        quarter = filtered.groupby("Quarter")["Production_MT"].mean()
        highest_year = int(annual.idxmax())
        highest_quarter = int(quarter.idxmax())
        st.markdown("#### Data-based observations")
        st.write(f"- Highest annual total in the selected period: **{highest_year}** ({annual.max():,.2f} MT).")
        st.write(f"- Highest average quarter in the selected period: **Q{highest_quarter}** ({quarter.max():,.2f} MT).")
        st.write(f"- Selected category: **{selected_crop}**.")
        st.markdown("#### Decision-support considerations")
        st.markdown("""
        - Review historical production patterns when preparing provincial agricultural plans.
        - Use forecasts as supplementary estimates, not guaranteed future production.
        - Investigate flagged unusual observations with agricultural personnel before assigning causes.
        - Consider weather, planting area, pest incidence, and other contextual information only when reliable supporting data are available.
        - Use municipal-level comparisons only if complete, relevant, and authorized municipal records are obtained.
        """)
        st.caption("Recommendations are planning considerations derived from the available production analysis; they do not establish causes of production changes.")

# ---------------------------------------------------------
# PAGE 6: REPORTS
# ---------------------------------------------------------
elif page == "Reports":
    st.subheader("Reports")
    st.write("Download the filtered production records and analytical outputs for documentation.")
    report = filtered[["Province", "Croptype", "Year", "Quarter", "Production_MT"]]
    st.dataframe(report, use_container_width=True, hide_index=True)
    st.download_button("Download production data report", report.to_csv(index=False).encode("utf-8"),
                       "corn_production_report.csv", "text/csv")
    st.caption("The report contains the records currently selected in the sidebar.")

st.markdown("---")
st.caption("Corn Production Time-Series Forecasting and Anomaly Detection in Agusan del Sur | Academic decision-support prototype")
