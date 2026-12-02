
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Corn Production Dashboard",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# DESIGN AND CSS
# =====================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #f5f8f5;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123a28 0%, #1c5639 100%);
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small {
    color: #ffffff !important;
}

/* SIDEBAR BRAND */
.sidebar-brand {
    color: #ffffff;
    font-size: 1.55rem;
    font-weight: 800;
    margin-bottom: 2px;
}

.sidebar-subtitle {
    color: #d4e8da;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: 1px;
}

.sidebar-greeting {
    color: #d5e9dc;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 5px;
}

.profile-card {
    background: rgba(255,255,255,.10);
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 13px;
    padding: 13px;
    margin: 8px 0 12px 0;
}

.profile-name {
    color: white;
    font-size: 1rem;
    font-weight: 800;
}

.profile-role {
    color: #d2e5d8;
    font-size: .78rem;
}

/* SIDEBAR BUTTONS */
section[data-testid="stSidebar"] .stButton button {
    background: #ffffff !important;
    color: #174b31 !important;
    border: 1px solid #ffffff !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
    min-height: 40px;
}

section[data-testid="stSidebar"] .stButton button p,
section[data-testid="stSidebar"] .stButton button span {
    color: #174b31 !important;
}

section[data-testid="stSidebar"] .stButton button:hover {
    background: #e5f1e8 !important;
    color: #123a28 !important;
}

/* SIDEBAR INPUTS */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
    background: #ffffff !important;
    color: #173b29 !important;
    -webkit-text-fill-color: #173b29 !important;
    border: 1px solid #c9d9ce !important;
    border-radius: 8px !important;
}

/* SELECTBOX */
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #c9d9ce !important;
    color: #173b29 !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] div {
    color: #173b29 !important;
    -webkit-text-fill-color: #173b29 !important;
}

/* DROPDOWN OPTIONS */
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background: #ffffff !important;
}

[role="option"] {
    background: #ffffff !important;
    color: #173b29 !important;
}

[role="option"] * {
    color: #173b29 !important;
}

[role="option"]:hover {
    background: #e9f4ec !important;
    color: #153f2b !important;
}

/* FILE UPLOADER */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,.10) !important;
    border: 1px dashed rgba(255,255,255,.65) !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.10) !important;
    border: 1px dashed rgba(255,255,255,.55) !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #ffffff !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #ffffff !important;
    color: #174b31 !important;
    border: 1px solid #d8e5db !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button * {
    color: #174b31 !important;
}

/* NAVIGATION */
section[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 7px;
}

section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,.07) !important;
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 9px !important;
    padding: 7px 10px !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(255,255,255,.17) !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* MULTISELECT */
section[data-testid="stSidebar"] [data-baseweb="tag"] {
    background: #26734d !important;
}

section[data-testid="stSidebar"] [data-baseweb="tag"] span {
    color: #ffffff !important;
}

/* MAIN HEADINGS */
h1, h2, h3 {
    color: #153f2b;
    font-weight: 700;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2ebe3;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 4px 14px rgba(24,65,42,.04);
}

[data-testid="stMetricLabel"] {
    color: #718176 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #174b31 !important;
    font-weight: 800;
}

/* BUTTONS */
.stButton button,
.stDownloadButton button {
    border-radius: 10px;
    font-weight: 700;
}

/* TABLES */
div[data-testid="stDataFrame"] {
    border: 1px solid #e2ebe3;
    border-radius: 12px;
    overflow: hidden;
}

/* HERO */
.hero {
    background: linear-gradient(115deg, #123a28, #26734d, #4b9668);
    border-radius: 20px;
    padding: 30px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 2rem;
    margin-bottom: 6px;
}

.hero p {
    color: #e6f4e9 !important;
    margin: 0;
}

.section-label {
    color: #26734d;
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}

hr {
    border-color: #e2ebe3;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOGIN SYSTEM
# =====================================================
def get_login_credentials():
    try:
        username = st.secrets["APP_USERNAME"]
        password = st.secrets["APP_PASSWORD"]
        return str(username), str(password)
    except Exception:
        return "admin", "corn1234"


def login_screen():
    st.markdown("""
    <div style="max-width:520px;margin:5vh auto 20px;text-align:center;">
        <div style="font-size:60px;">🌽</div>
        <h1 style="color:#174b31;">Corn Production Dashboard</h1>
        <p style="color:#718176;">
            Data-driven insights for agricultural planning
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("login_form"):
        st.markdown("### Welcome back")

        username = st.text_input(
            "Username",
            placeholder="Enter your username"
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password"
        )

        submitted = st.form_submit_button(
            "Sign in",
            use_container_width=True,
            type="primary"
        )

    if submitted:
        expected_user, expected_password = get_login_credentials()

        if username == expected_user and password == expected_password:
            st.session_state["authenticated"] = True
            st.session_state["username"] = username
            st.rerun()
        else:
            st.error("Incorrect username or password.")

    st.info("Demo account: admin / corn1234")
    st.caption("Academic prototype login only.")


if not st.session_state.get("authenticated", False):
    login_screen()
    st.stop()


# =====================================================
# DATA PREPARATION
# =====================================================
@st.cache_data
def prepare_data(raw):
    df = raw.copy()

    df.columns = [
        str(c).strip().replace("\ufeff", "")
        for c in df.columns
    ]

    required = [
        "Province",
        "Croptype",
        "Year",
        "Quarter",
        "Production_MT"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["Province"] = df["Province"].astype(str).str.strip()
    df["Croptype"] = df["Croptype"].astype(str).str.strip()

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

    quarter_text = (
        df["Quarter"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["Quarter"] = pd.to_numeric(
        quarter_text.str.extract(r"([1-4])", expand=False),
        errors="coerce"
    )

    df["Production_MT"] = pd.to_numeric(
        df["Production_MT"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Year", "Quarter", "Production_MT"]
    ).copy()

    df = df[df["Quarter"].between(1, 4)].copy()

    if df.empty:
        raise ValueError("No valid records found.")

    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)

    df["Croptype"] = df["Croptype"].replace({
        "Corn": "Total Corn"
    })

    month_map = {1: 1, 2: 4, 3: 7, 4: 10}

    df["Date"] = pd.to_datetime({
        "year": df["Year"],
        "month": df["Quarter"].map(month_map),
        "day": 1
    })

    df["Period"] = (
        df["Year"].astype(str)
        + " Q"
        + df["Quarter"].astype(str)
    )

    df = df.sort_values(
        ["Croptype", "Date"]
    ).reset_index(drop=True)

    return df


def read_uploaded_file(upload):
    if upload is None:
        return None

    try:
        return pd.read_csv(
            upload,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )
    except Exception:
        upload.seek(0)
        return pd.read_csv(upload, encoding="utf-8-sig")


def get_data():
    uploaded = st.sidebar.file_uploader(
        "📁 Upload cleaned PSA CSV",
        type=["csv"],
        help="Expected columns: Province, Croptype, Year, Quarter, Production_MT"
    )

    if uploaded is not None:
        return prepare_data(read_uploaded_file(uploaded))

    csv_path = "clean_corn_agusan_del_sur_2010_2025.csv"

    if os.path.exists(csv_path):
        raw = pd.read_csv(
            csv_path,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )
        return prepare_data(raw)

    st.sidebar.warning(
        "Dataset not found. Upload your cleaned CSV above."
    )
    st.stop()


try:
    df = get_data()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()


# =====================================================
# FORECASTING FUNCTIONS
# =====================================================
def quarterly_series(category):
    sub = df[
        df["Croptype"] == category
    ].sort_values("Date")

    series = (
        sub.set_index("Date")["Production_MT"]
        .asfreq("QS")
    )

    if series.isna().any():
        series = series.interpolate(limit_direction="both")

    return series


def forecast_analysis(series):
    series = series.dropna().astype(float)

    if len(series) < 16:
        raise ValueError(
            "At least 16 quarterly observations are recommended."
        )

    train = series.iloc[:-8]
    test = series.iloc[-8:]

    baseline_pred = np.tile(
        train.iloc[-4:].to_numpy(),
        2
    )[:len(test)]

    baseline_mae = mean_absolute_error(test, baseline_pred)

    baseline_rmse = np.sqrt(
        mean_squared_error(test, baseline_pred)
    )

    scale = np.mean(
        np.abs(
            train.iloc[4:].to_numpy()
            - train.iloc[:-4].to_numpy()
        )
    )

    baseline_mase = baseline_mae / scale if scale else np.nan

    results = {
        "Seasonal Naive": {
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "MASE": baseline_mase
        }
    }

    best_name = "Seasonal Naive"
    best_mae = baseline_mae

    try:
        fitted = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)

        pred = fitted.forecast(len(test))

        mae = mean_absolute_error(test, pred)
        rmse = np.sqrt(mean_squared_error(test, pred))
        mase = mae / scale if scale else np.nan

        results["Holt-Winters"] = {
            "MAE": mae,
            "RMSE": rmse,
            "MASE": mase
        }

        if mae < best_mae:
            best_name = "Holt-Winters"
            best_mae = mae

    except Exception:
        pass

    if best_name == "Holt-Winters":
        final_fit = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated"
        ).fit(optimized=True)

        future = final_fit.forecast(4).to_numpy()
    else:
        future = series.iloc[-4:].to_numpy()

    return (
        results,
        best_name,
        np.maximum(np.asarray(future, dtype=float), 0)
    )


# =====================================================
# ANOMALY DETECTION
# =====================================================
def anomaly_analysis(series):
    series = series.dropna().astype(float)

    if len(series) < 12:
        raise ValueError(
            "At least 12 quarterly observations are required."
        )

    fitted = STL(
        series,
        period=4,
        robust=True
    ).fit()

    residual = fitted.resid
    median = np.median(residual)
    mad = np.median(np.abs(residual - median))

    if mad == 0:
        scores = np.zeros(len(residual))
    else:
        scores = 0.6745 * (residual - median) / mad

    return pd.DataFrame({
        "Date": series.index,
        "Production_MT": series.values,
        "Residual": np.asarray(residual),
        "Modified Z-Score": np.asarray(scores),
        "Potential Anomaly": np.abs(np.asarray(scores)) > 3.5
    })


# =====================================================
# CHART DESIGN
# =====================================================
def style_chart(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font=dict(
            family="DM Sans, sans-serif",
            color="#33483a"
        ),
        margin=dict(l=12, r=12, t=45, b=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        xaxis=dict(
            showgrid=False,
            linecolor="#dce7de"
        ),
        yaxis=dict(
            gridcolor="#edf2ee",
            zeroline=False,
            linecolor="#dce7de"
        )
    )

    return fig


def page_header(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="section-label">{eyebrow}</div>
        <h2 style="margin-top:0">{title}</h2>
        <p style="color:#718176">{description}</p>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# SIDEBAR NAVIGATION AND PROFILE
# =====================================================
with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">🌽 Corn Insights</div>
        <div class="sidebar-subtitle">
            AGUSAN DEL SUR · QUARTERLY DATA
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    username = st.session_state.get("username", "Analyst")

    st.markdown(
        f"""
        <div class="profile-card">
            <div class="sidebar-greeting">HI, {username.upper()}</div>
            <div class="profile-name">👤 {username}</div>
            <div class="profile-role">Dashboard Analyst</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button("↪  Log out", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state.pop("username", None)
        st.rerun()

    st.markdown("---")

    st.markdown("### 🏠 HOME")

    page_names = [
        "Dashboard Overview",
        "Data Exploration",
        "Forecasting Analysis",
        "Anomaly Detection",
        "Insights & Decision Support",
        "Reports"
    ]

    page_icons = {
        "Dashboard Overview": "🏠",
        "Data Exploration": "📊",
        "Forecasting Analysis": "📈",
        "Anomaly Detection": "🔎",
        "Insights & Decision Support": "💡",
        "Reports": "📄"
    }

    st.markdown("### 📂 DASHBOARDS")

    page = st.radio(
        "Navigation",
        page_names,
        format_func=lambda p: f"{page_icons[p]}  {p}",
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### ⚙️ DATA FILTERS")

    crop_options = sorted(
        df["Croptype"].dropna().unique().tolist()
    )

    selected_crop = st.selectbox(
        "Corn category",
        crop_options
    )

    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())

    if min_year == max_year:
        year_range = (min_year, max_year)
    else:
        year_range = st.slider(
            "Year range",
            min_year,
            max_year,
            (min_year, max_year)
        )

    selected_quarters = st.multiselect(
        "Quarter",
        [1, 2, 3, 4],
        default=[1, 2, 3, 4],
        format_func=lambda q: f"Q{q}"
    )

    if not selected_quarters:
        selected_quarters = [1, 2, 3, 4]


# =====================================================
# FILTERED DATA
# =====================================================
filtered = df[
    (df["Croptype"] == selected_crop)
    & (df["Year"].between(year_range[0], year_range[1]))
    & (df["Quarter"].isin(selected_quarters))
].copy()


# =====================================================
# MAIN HEADER
# =====================================================
st.markdown("""
<div class="hero">
    <div style="font-size:.78rem;font-weight:800;letter-spacing:1.4px;">
        AGRICULTURAL PLANNING · ANALYTICS
    </div>
    <h1>🌽 Corn Production Dashboard</h1>
    <p>
        Time-series forecasting and anomaly detection
        for evidence-based agricultural planning in Agusan del Sur.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# PAGE 1: DASHBOARD OVERVIEW
# =====================================================
if page == "Dashboard Overview":

    page_header(
        "OVERVIEW",
        "Production at a glance",
        "A summary of historical corn production based on the selected filters."
    )

    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        total = filtered["Production_MT"].sum()
        avg = filtered["Production_MT"].mean()

        peak = filtered.loc[
            filtered["Production_MT"].idxmax()
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Production", f"{total:,.2f} MT")
        c2.metric("Quarterly Average", f"{avg:,.2f} MT")
        c3.metric("Records Displayed", f"{len(filtered):,}")
        c4.metric(
            "Highest Quarter",
            f"{int(peak['Year'])} Q{int(peak['Quarter'])}"
        )

    st.markdown("### Production Trends")

    trend = df[
        df["Year"].between(year_range[0], year_range[1])
    ]

    trend = trend[
        trend["Quarter"].isin(selected_quarters)
    ]

    annual = trend.groupby(
        ["Year", "Croptype"],
        as_index=False
    )["Production_MT"].sum()

    if not annual.empty:
        fig = px.line(
            annual,
            x="Year",
            y="Production_MT",
            color="Croptype",
            markers=True,
            color_discrete_sequence=[
                "#26734d",
                "#8bbf74",
                "#d1a84b"
            ]
        )

        fig.update_traces(line_width=3, marker_size=7)

        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            style_chart(fig, 410),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:
        st.markdown("### Average by Quarter")

        qdata = trend.groupby(
            "Quarter",
            as_index=False
        )["Production_MT"].mean()

        qdata["Quarter"] = qdata["Quarter"].map(
            lambda q: f"Q{q}"
        )

        if not qdata.empty:
            qfig = px.bar(
                qdata,
                x="Quarter",
                y="Production_MT",
                color_discrete_sequence=["#43865c"]
            )

            qfig.update_layout(
                xaxis_title="Quarter",
                yaxis_title="Average Production (MT)"
            )

            st.plotly_chart(
                style_chart(qfig, 330),
                use_container_width=True
            )

    with right:
        st.markdown("### Production by Corn Category")

        crop_summary = trend.groupby(
            "Croptype",
            as_index=False
        )["Production_MT"].sum()

        if not crop_summary.empty:
            pfig = px.pie(
                crop_summary,
                names="Croptype",
                values="Production_MT",
                hole=0.62,
                color_discrete_sequence=[
                    "#26734d",
                    "#8bbf74",
                    "#d1a84b"
                ]
            )

            pfig.update_traces(
                textposition="inside",
                textinfo="percent"
            )

            st.plotly_chart(
                style_chart(pfig, 330),
                use_container_width=True
            )

    st.caption(
        "Figures are calculated from the loaded dataset."
    )


# =====================================================
# PAGE 2: DATA EXPLORATION
# =====================================================
elif page == "Data Exploration":

    page_header(
        "DATA",
        "Explore the Dataset",
        "Review production patterns, compare quarters, and inspect the records."
    )

    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        col_a, col_b = st.columns(2)

        annual = filtered.groupby(
            "Year",
            as_index=False
        )["Production_MT"].sum()

        with col_a:
            fig = px.bar(
                annual,
                x="Year",
                y="Production_MT",
                title=f"Annual {selected_crop} Production",
                color_discrete_sequence=["#26734d"]
            )

            st.plotly_chart(
                style_chart(fig, 350),
                use_container_width=True
            )

        with col_b:
            qdata = filtered.groupby(
                "Quarter",
                as_index=False
            )["Production_MT"].mean()

            qdata["Quarter"] = qdata["Quarter"].map(
                lambda q: f"Q{q}"
            )

            figq = px.bar(
                qdata,
                x="Quarter",
                y="Production_MT",
                title="Average Production by Quarter",
                color_discrete_sequence=["#8bbf74"]
            )

            st.plotly_chart(
                style_chart(figq, 350),
                use_container_width=True
            )

        st.markdown("### Dataset Records")

        view = filtered[
            ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
        ].copy()

        view["Quarter"] = view["Quarter"].map(
            lambda q: f"Q{q}"
        )

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Filtered CSV",
            view.to_csv(index=False).encode("utf-8"),
            "filtered_corn_production.csv",
            "text/csv"
        )


# =====================================================
# PAGE 3: FORECASTING ANALYSIS
# =====================================================
elif page == "Forecasting Analysis":

    page_header(
        "PREDICTIVE ANALYTICS",
        "Forecasting Analysis",
        "Compare forecasting approaches and estimate production for the next four quarters."
    )

    st.info(
        "Model evaluation uses the last eight observed quarters as a test set. "
        "The selected model is then refitted using the available history."
    )

    try:
        series = quarterly_series(selected_crop)

        results, best_model, future = forecast_analysis(series)

        metrics = pd.DataFrame(results).T

        c1, c2 = st.columns([1, 2])

        with c1:
            st.metric("Selected Model", best_model)
            st.metric("History Available", f"{len(series)} quarters")

        with c2:
            st.markdown("### Model Evaluation")

            st.dataframe(
                metrics.round(3),
                use_container_width=True
            )

        future_dates = pd.date_range(
            start=series.index[-1] + pd.offsets.QuarterBegin(),
            periods=4,
            freq="QS"
        )

        forecast_df = pd.DataFrame({
            "Period": [
                f"{d.year} Q{d.quarter}"
                for d in future_dates
            ],
            "Forecasted Production (MT)": future
        })

        st.markdown("### Next Four Quarters")

        st.dataframe(
            forecast_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines+markers",
                name="Historical Production",
                line=dict(color="#26734d", width=3)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=future,
                mode="lines+markers",
                name="Forecast",
                line=dict(color="#d1a84b", width=3, dash="dash")
            )
        )

        fig.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            style_chart(fig, 430),
            use_container_width=True
        )

        st.download_button(
            "⬇ Download Forecast",
            forecast_df.to_csv(index=False).encode("utf-8"),
            "corn_production_forecast.csv",
            "text/csv"
        )

        st.caption(
            "MAE = Mean Absolute Error · "
            "RMSE = Root Mean Squared Error · "
            "MASE = Mean Absolute Scaled Error."
        )

    except Exception as exc:
        st.error(
            f"Forecasting analysis could not be completed: {exc}"
        )


# =====================================================
# PAGE 4: ANOMALY DETECTION
# =====================================================
elif page == "Anomaly Detection":

    page_header(
        "PATTERN MONITORING",
        "Anomaly Detection",
        "Identify unusual production observations that may need further investigation."
    )

    st.info(
        "Potential anomalies are observations that differ from the estimated "
        "seasonal pattern. A flag does not explain why the change occurred."
    )

    try:
        series = quarterly_series(selected_crop)
        anomalies = anomaly_analysis(series)

        flagged = anomalies[
            anomalies["Potential Anomaly"]
        ]

        a, b, c = st.columns(3)

        a.metric("Observations Analyzed", len(anomalies))
        b.metric("Potential Anomalies", len(flagged))
        c.metric("Detection Threshold", "±3.5")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=anomalies["Date"],
                y=anomalies["Production_MT"],
                mode="lines",
                name="Production",
                line=dict(color="#26734d", width=3)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=flagged["Date"],
                y=flagged["Production_MT"],
                mode="markers",
                name="Potential Anomaly",
                marker=dict(
                    size=12,
                    color="#c58b32",
                    symbol="diamond"
                )
            )
        )

        fig.update_layout(
            xaxis_title="Quarter",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            style_chart(fig, 420),
            use_container_width=True
        )

        if flagged.empty:
            st.success(
                "No potential anomalies were flagged using the selected threshold."
            )
        else:
            st.markdown("### Observations Flagged for Review")

            flagged_view = flagged.copy()

            flagged_view["Date"] = (
                flagged_view["Date"].dt.strftime("%Y Q")
                + flagged_view["Date"].dt.quarter.astype(str)
            )

            st.dataframe(
                flagged_view.round(3),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇ Download Flagged Observations",
                flagged_view.to_csv(index=False).encode("utf-8"),
                "potential_corn_anomalies.csv",
                "text/csv"
            )

        st.caption(
            "Method: STL seasonal decomposition (period 4) "
            "and modified z-score threshold greater than 3.5."
        )

    except Exception as exc:
        st.error(
            f"Anomaly detection could not be completed: {exc}"
        )


# =====================================================
# PAGE 5: INSIGHTS AND DECISION SUPPORT
# =====================================================
elif page == "Insights & Decision Support":

    page_header(
        "PLANNING SUPPORT",
        "Insights & Decision Support",
        "Translate observed production patterns into practical points for agricultural planning."
    )

    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        annual = filtered.groupby("Year")["Production_MT"].sum()
        quarter = filtered.groupby("Quarter")["Production_MT"].mean()

        highest_year = int(annual.idxmax())
        highest_quarter = int(quarter.idxmax())

        col1, col2 = st.columns(2)

        col1.metric(
            "Highest Annual Total",
            str(highest_year),
            f"{annual.max():,.2f} MT"
        )

        col2.metric(
            "Highest Average Quarter",
            f"Q{highest_quarter}",
            f"{quarter.max():,.2f} MT"
        )

        st.markdown("### Data-Based Observations")

        st.markdown(
            f"""
            - The highest annual total within the selected period
              occurred in **{highest_year}**, with
              **{annual.max():,.2f} MT**.

            - The highest average production among the selected
              quarters was **Q{highest_quarter}**, with
              **{quarter.max():,.2f} MT**.

            - The selected corn category is **{selected_crop}**.
            """
        )

        st.markdown("### Decision-Support Considerations")

        st.markdown("""
        - Review historical production patterns when preparing provincial agricultural plans.
        - Treat forecast values as supplementary estimates, not guaranteed future production.
        - Investigate unusual observations with agricultural personnel before assigning causes.
        - Consider weather, planting area, pest incidence, and other contextual information only when reliable supporting data are available.
        - Use municipal-level comparisons only if complete, relevant, and authorized municipal records are obtained.
        """)

        st.caption(
            "These are planning considerations based on the available production data. "
            "They do not establish the causes of production changes."
        )


# =====================================================
# PAGE 6: REPORTS
# =====================================================
elif page == "Reports":

    page_header(
        "EXPORT CENTER",
        "Reports and Downloads",
        "Review the current filtered records and export them for documentation."
    )

    report = filtered[
        ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
    ].copy()

    report["Quarter"] = report["Quarter"].map(
        lambda q: f"Q{q}"
    )

    r1, r2, r3 = st.columns(3)

    r1.metric("Report Records", f"{len(report):,}")
    r2.metric("Corn Category", selected_crop)
    r3.metric(
        "Selected Years",
        f"{year_range[0]}–{year_range[1]}"
    )

    st.markdown("### Production Data Report")

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Production Data Report",
        report.to_csv(index=False).encode("utf-8"),
        "corn_production_report.csv",
        "text/csv"
    )

    st.caption(
        "The report contains the records currently selected in the sidebar."
    )


# =====================================================
# FOOTER
# =====================================================
st.markdown("---")

st.markdown(
    """
    <p style="
        text-align:center;
        color:#829187;
        font-size:.82rem;
    ">
    Corn Production Time-Series Forecasting and Anomaly Detection
    in Agusan del Sur · Academic Decision-Support Dashboard
    </p>
    """,
    unsafe_allow_html=True
)
