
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
    page_title="Corn Production Analytics",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# SESSION STATE
# =====================================================

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if "username" not in st.session_state:
    st.session_state["username"] = ""

if "profile_photo" not in st.session_state:
    st.session_state["profile_photo"] = None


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
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #103522 0%,
        #174b31 55%,
        #123a28 100%
    );
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption {
    color: #ffffff !important;
}

/* PROFILE */

.profile-heading {
    text-align: center;
    color: #d6e9dc;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}

.profile-name {
    color: #ffffff;
    text-align: center;
    font-size: 1.05rem;
    font-weight: 800;
    margin-top: 7px;
}

.profile-role {
    color: #d0e4d7;
    text-align: center;
    font-size: 0.75rem;
    margin-bottom: 5px;
}

.profile-status {
    color: #bce8c8;
    text-align: center;
    font-size: 0.70rem;
    margin-bottom: 8px;
}

/* SIDEBAR NAVIGATION */

section[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 9px !important;
    padding: 8px 10px !important;
    min-height: 38px;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.17) !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label p,
section[data-testid="stSidebar"] [role="radiogroup"] label span {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* SIDEBAR INPUTS */

section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
    background: #ffffff !important;
    color: #173b29 !important;
    -webkit-text-fill-color: #173b29 !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #c9d9ce !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] div {
    color: #173b29 !important;
    -webkit-text-fill-color: #173b29 !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[role="option"] {
    background: #ffffff !important;
    color: #173b29 !important;
}

[role="option"]:hover {
    background: #e9f4ec !important;
}

/* PROFILE PHOTO UPLOADER */

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.07) !important;
    border: 1px dashed rgba(255,255,255,0.55) !important;
    border-radius: 10px !important;
    padding: 7px !important;
}

/* Upload instructions */

section[data-testid="stSidebar"]
[data-testid="stFileUploaderDropzoneInstructions"],
section[data-testid="stSidebar"]
[data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"]
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Browse Files button */

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] button {
    background: #ffffff !important;
    color: #174b31 !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] button p,
section[data-testid="stSidebar"]
[data-testid="stFileUploader"] button span {
    color: #174b31 !important;
    -webkit-text-fill-color: #174b31 !important;
}

/* Uploaded file name */

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] small {
    color: #ffffff !important;
}

/* LOGOUT BUTTON */

.st-key-logout_btn {
    width: 100%;
    margin-top: 5px;
}

.st-key-logout_btn button {
    width: 100%;
    background: #ffffff !important;
    color: #174b31 !important;
    border: 1px solid #ffffff !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
    min-height: 42px;
}

.st-key-logout_btn button p,
.st-key-logout_btn button span,
.st-key-logout_btn button div {
    color: #174b31 !important;
    -webkit-text-fill-color: #174b31 !important;
}

.st-key-logout_btn button:hover {
    background: #e5f1e8 !important;
}

/* MAIN CONTENT */

h1, h2, h3 {
    color: #153f2b;
    font-weight: 700;
}

.hero {
    background: linear-gradient(
        115deg,
        #103522,
        #26734d,
        #65a879
    );
    border-radius: 18px;
    padding: 30px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white !important;
    font-size: 2rem;
    margin-bottom: 8px;
}

.hero p {
    color: #e6f4e9 !important;
    margin: 0;
}

.feature-card {
    background: #ffffff;
    border: 1px solid #dce8de;
    border-radius: 14px;
    padding: 17px;
    min-height: 115px;
    box-shadow: 0 3px 12px rgba(24,65,42,0.04);
}

.feature-icon {
    font-size: 1.7rem;
    margin-bottom: 5px;
}

.feature-title {
    color: #174b31;
    font-weight: 800;
    font-size: 1rem;
}

.feature-description {
    color: #718176;
    font-size: 0.82rem;
    margin-top: 5px;
}

.section-label {
    color: #26734d;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2ebe3;
    border-radius: 14px;
    padding: 17px;
    box-shadow: 0 4px 14px rgba(24,65,42,0.04);
}

[data-testid="stMetricLabel"] {
    color: #718176 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #174b31 !important;
    font-weight: 800;
}

.stButton button,
.stDownloadButton button {
    border-radius: 9px;
    font-weight: 700;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #e2ebe3;
    border-radius: 12px;
    overflow: hidden;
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
        return (
            str(st.secrets["APP_USERNAME"]),
            str(st.secrets["APP_PASSWORD"])
        )
    except Exception:
        return "admin", "corn1234"


def login_screen():

    st.markdown("""
    <div style="
        max-width:520px;
        margin:7vh auto 20px;
        text-align:center;
    ">
        <div style="font-size:65px;">🌽</div>
        <h1 style="color:#174b31;">
            Corn Production Analytics
        </h1>
        <p style="color:#718176;">
            Explore, analyze, and forecast corn production data.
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

        if (
            username == expected_user
            and password == expected_password
        ):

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
# SIDEBAR: PROFILE AND NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;margin-bottom:5px;">
        <div style="
            font-size:1.35rem;
            font-weight:800;
            color:white;
        ">
            🌽 CORN INSIGHTS
        </div>
        <div style="
            font-size:0.68rem;
            color:#cde2d3;
            letter-spacing:1px;
        ">
            AGUSAN DEL SUR · QUARTERLY DATA
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    username = st.session_state.get("username", "Analyst")

    st.markdown(
        '<div class="profile-heading">USER PROFILE</div>',
        unsafe_allow_html=True
    )

    # PROFILE PHOTO UPLOAD
    profile_photo = st.file_uploader(
        "Upload profile photo",
        type=["png", "jpg", "jpeg"],
        key="profile_photo_upload"
    )

    if profile_photo is not None:
        st.session_state["profile_photo"] = profile_photo.getvalue()

    saved_photo = st.session_state.get("profile_photo")

    # Small and centered profile photo
    if saved_photo:

        photo_col1, photo_col2, photo_col3 = st.columns([1, 2, 1])

        with photo_col2:
            st.image(
                saved_photo,
                width=85
            )

    else:

        st.markdown("""
        <div style="
            width:85px;
            height:85px;
            border-radius:50%;
            background:#dceadd;
            margin:10px auto;
            display:flex;
            align-items:center;
            justify-content:center;
            font-size:38px;
        ">
            👤
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="profile-name">{username}</div>
        <div class="profile-role">Agricultural Data Analyst</div>
        <div class="profile-status">🟢 Online</div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### 🏠 HOME")

    page_options = [
        "Home",
        "Dashboard Overview",
        "Data Exploration",
        "Data Mining Analysis",
        "Interactive Visualization",
        "Interpretation & Insights",
        "Decision Support",
        "Reporting"
    ]

    page_icons = {
        "Home": "🏠",
        "Dashboard Overview": "📊",
        "Data Exploration": "🗂️",
        "Data Mining Analysis": "🔎",
        "Interactive Visualization": "📈",
        "Interpretation & Insights": "💡",
        "Decision Support": "🤝",
        "Reporting": "📄"
    }

    page = st.radio(
        "Navigation",
        page_options,
        format_func=lambda p: f"{page_icons[p]}  {p}",
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.markdown("---")

    st.markdown("### ⚙️ DATA SOURCE")

    uploaded_data = st.file_uploader(
        "Upload cleaned PSA CSV",
        type=["csv"],
        key="dataset_upload",
        help=(
            "Expected columns: Province, Croptype, Year, "
            "Quarter, Production_MT"
        )
    )

    st.markdown("---")
    st.markdown("### 🎛️ DATA FILTERS")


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

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["Province"] = (
        df["Province"]
        .astype(str)
        .str.strip()
    )

    df["Croptype"] = (
        df["Croptype"]
        .astype(str)
        .str.strip()
    )

    df["Year"] = pd.to_numeric(
        df["Year"],
        errors="coerce"
    )

    quarter_text = (
        df["Quarter"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Supports values such as 1, Q1, Quarter 1
    df["Quarter"] = pd.to_numeric(
        quarter_text.str.extract(
            r"([1-4])",
            expand=False
        ),
        errors="coerce"
    )

    df["Production_MT"] = pd.to_numeric(
        df["Production_MT"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Year",
            "Quarter",
            "Production_MT"
        ]
    ).copy()

    df = df[
        df["Quarter"].between(1, 4)
    ].copy()

    if df.empty:
        raise ValueError(
            "No valid records found in the dataset."
        )

    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)

    df["Croptype"] = df["Croptype"].replace({
        "Corn": "Total Corn"
    })

    month_map = {
        1: 1,
        2: 4,
        3: 7,
        4: 10
    }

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

    return df.sort_values(
        ["Croptype", "Date"]
    ).reset_index(drop=True)


def load_dataset(upload):

    if upload is not None:

        upload.seek(0)

        raw = pd.read_csv(
            upload,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

        return prepare_data(raw)

    csv_path = "clean_corn_agusan_del_sur_2010_2025.csv"

    if os.path.exists(csv_path):

        raw = pd.read_csv(
            csv_path,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

        return prepare_data(raw)

    return None


try:

    df = load_dataset(uploaded_data)

except Exception as exc:

    st.error(
        f"Could not load the dataset: {exc}"
    )

    st.stop()


if df is None:

    st.warning(
        "Dataset not found. Upload your cleaned PSA CSV "
        "in the sidebar or place "
        "clean_corn_agusan_del_sur_2010_2025.csv "
        "beside app.py."
    )

    st.stop()


# =====================================================
# SIDEBAR: FILTERS
# =====================================================

with st.sidebar:

    crop_options = sorted(
        df["Croptype"].dropna().unique().tolist()
    )

    selected_crop = st.selectbox(
        "Corn Category",
        crop_options,
        key="crop_filter"
    )

    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())

    if min_year == max_year:

        year_range = (
            min_year,
            max_year
        )

        st.caption(f"Year: {min_year}")

    else:

        year_range = st.slider(
            "Year Range",
            min_year,
            max_year,
            (min_year, max_year),
            key="year_filter"
        )

    selected_quarters = st.multiselect(
        "Quarter",
        [1, 2, 3, 4],
        default=[1, 2, 3, 4],
        format_func=lambda q: f"Q{q}",
        key="quarter_filter"
    )

    if not selected_quarters:
        selected_quarters = [1, 2, 3, 4]

    st.markdown("---")

    # LOGOUT BUTTON
    if st.button(
        "↪  Log Out",
        key="logout_btn",
        use_container_width=True
    ):

        st.session_state["authenticated"] = False
        st.session_state.pop("username", None)
        st.session_state.pop("profile_photo", None)

        st.rerun()


# =====================================================
# FILTERED DATA
# =====================================================

filtered = df[
    (df["Croptype"] == selected_crop)
    & (
        df["Year"].between(
            year_range[0],
            year_range[1]
        )
    )
    & (
        df["Quarter"].isin(
            selected_quarters
        )
    )
].copy()


# =====================================================
# COMMON FUNCTIONS
# =====================================================

def page_header(eyebrow, title, description):

    st.markdown(
        f"""
        <div class="section-label">{eyebrow}</div>
        <h2 style="margin-top:0;">{title}</h2>
        <p style="color:#718176;">{description}</p>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig, height=380):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font=dict(
            family="DM Sans, sans-serif",
            color="#33483a"
        ),
        margin=dict(
            l=15,
            r=15,
            t=45,
            b=15
        ),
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


def quarterly_series(category):

    sub = df[
        df["Croptype"] == category
    ].copy()

    # Aggregate duplicate dates before creating time series
    series = (
        sub.groupby("Date")["Production_MT"]
        .sum()
        .sort_index()
    )

    # Create a complete quarterly date index
    full_index = pd.date_range(
        start=series.index.min(),
        end=series.index.max(),
        freq="QS"
    )

    series = series.reindex(full_index)

    if series.isna().any():
        series = series.interpolate(
            limit_direction="both"
        )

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

    baseline_mae = mean_absolute_error(
        test,
        baseline_pred
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            test,
            baseline_pred
        )
    )

    scale = np.mean(
        np.abs(
            train.iloc[4:].to_numpy()
            - train.iloc[:-4].to_numpy()
        )
    )

    baseline_mase = (
        baseline_mae / scale
        if scale
        else np.nan
    )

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

        prediction = fitted.forecast(
            len(test)
        )

        mae = mean_absolute_error(
            test,
            prediction
        )

        rmse = np.sqrt(
            mean_squared_error(
                test,
                prediction
            )
        )

        mase = (
            mae / scale
            if scale
            else np.nan
        )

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

        future = seasonal_naive_forecast(
            series,
            4
        )

    future = np.maximum(
        np.asarray(future, dtype=float),
        0
    )

    return (
        results,
        best_name,
        future
    )


def seasonal_naive_forecast(series, steps):

    values = list(series.astype(float).values)

    forecasts = []

    for _ in range(steps):

        if len(values) >= 4:
            prediction = values[-4]
        else:
            prediction = values[-1]

        forecasts.append(prediction)
        values.append(prediction)

    return np.asarray(forecasts)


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

    mad = np.median(
        np.abs(residual - median)
    )

    if mad == 0:

        scores = np.zeros(
            len(residual)
        )

    else:

        scores = (
            0.6745
            * (residual - median)
            / mad
        )

    return pd.DataFrame({
        "Date": series.index,
        "Production_MT": series.values,
        "Residual": np.asarray(residual),
        "Modified Z-Score": np.asarray(scores),
        "Potential Anomaly": (
            np.abs(np.asarray(scores)) > 3.5
        )
    })


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div style="
        font-size:0.76rem;
        font-weight:800;
        letter-spacing:1.4px;
    ">
        AGRICULTURAL PLANNING · ANALYTICS
    </div>

    <h1>🌽 Corn Production Analytics Dashboard</h1>

    <p>
        Time-series forecasting and anomaly detection for
        evidence-based agricultural planning in Agusan del Sur.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    page_header(
        "WELCOME",
        "Corn Production Analytics",
        "Explore the main features of the agricultural decision-support dashboard."
    )

    st.markdown("### Project Features")

    features = [
        (
            "🗂️",
            "Data Exploration",
            "Dataset summaries, production distributions, historical trends, and quarterly patterns."
        ),
        (
            "🔎",
            "Data Mining Analysis",
            "Forecasting results, anomaly detection outputs, and model evaluation metrics."
        ),
        (
            "📈",
            "Interactive Visualization",
            "Charts, filters, and comparisons for Total Corn, Yellow Corn, and White Corn."
        ),
        (
            "💡",
            "Interpretation & Insights",
            "Explanations of observed trends, forecasts, and detected anomalies."
        ),
        (
            "🤝",
            "Decision Support",
            "Evidence-based recommendations for agricultural planning and further investigation."
        ),
        (
            "📄",
            "Reporting",
            "Generate and download analytical summaries and reports."
        )
    ]

    for row_start in range(0, len(features), 3):

        cols = st.columns(3)

        for col, feature in zip(
            cols,
            features[row_start:row_start + 3]
        ):

            icon, title, description = feature

            with col:

                st.markdown(
                    f"""
                    <div class="feature-card">
                        <div class="feature-icon">{icon}</div>
                        <div class="feature-title">{title}</div>
                        <div class="feature-description">{description}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.markdown("### Dataset Snapshot")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    c2.metric(
        "Corn Categories",
        df["Croptype"].nunique()
    )

    c3.metric(
        "First Year",
        int(df["Year"].min())
    )

    c4.metric(
        "Latest Year",
        int(df["Year"].max())
    )

    st.info(
        "Use the navigation menu on the left to explore the dashboard. "
        "You can also change the data filters in the sidebar."
    )


# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

elif page == "Dashboard Overview":

    page_header(
        "OVERVIEW",
        "Production at a Glance",
        "A summary of historical corn production based on the selected filters."
    )

    if filtered.empty:

        st.warning(
            "No records match the selected filters."
        )

    else:

        total = filtered["Production_MT"].sum()

        average = filtered["Production_MT"].mean()

        peak = filtered.loc[
            filtered["Production_MT"].idxmax()
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Production",
            f"{total:,.2f} MT"
        )

        c2.metric(
            "Quarterly Average",
            f"{average:,.2f} MT"
        )

        c3.metric(
            "Records Displayed",
            f"{len(filtered):,}"
        )

        c4.metric(
            "Highest Quarter",
            f"{int(peak['Year'])} Q{int(peak['Quarter'])}"
        )

    st.markdown("### Historical Production Trends")

    trend = df[
        df["Year"].between(
            year_range[0],
            year_range[1]
        )
        & df["Quarter"].isin(selected_quarters)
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

        fig.update_traces(
            line_width=3,
            marker_size=7
        )

        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            style_chart(fig, 420),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        st.markdown("### Average Production by Quarter")

        qdata = trend.groupby(
            "Quarter",
            as_index=False
        )["Production_MT"].mean()

        qdata["Quarter"] = qdata["Quarter"].map(
            lambda q: f"Q{q}"
        )

        if not qdata.empty:

            fig = px.bar(
                qdata,
                x="Quarter",
                y="Production_MT",
                color_discrete_sequence=["#43865c"]
            )

            st.plotly_chart(
                style_chart(fig, 330),
                use_container_width=True
            )

    with right:

        st.markdown("### Production by Corn Category")

        crop_summary = trend.groupby(
            "Croptype",
            as_index=False
        )["Production_MT"].sum()

        if not crop_summary.empty:

            fig = px.pie(
                crop_summary,
                names="Croptype",
                values="Production_MT",
                hole=0.60,
                color_discrete_sequence=[
                    "#26734d",
                    "#8bbf74",
                    "#d1a84b"
                ]
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent"
            )

            st.plotly_chart(
                style_chart(fig, 330),
                use_container_width=True
            )


# =====================================================
# DATA EXPLORATION
# =====================================================

elif page == "Data Exploration":

    page_header(
        "DATA",
        "Explore the Dataset",
        "Review production patterns, compare quarters, and inspect the records."
    )

    if filtered.empty:

        st.warning(
            "No records match the selected filters."
        )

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

            fig = px.bar(
                qdata,
                x="Quarter",
                y="Production_MT",
                title="Average Production by Quarter",
                color_discrete_sequence=["#8bbf74"]
            )

            st.plotly_chart(
                style_chart(fig, 350),
                use_container_width=True
            )

        st.markdown("### Dataset Summary")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Mean Production",
            f"{filtered['Production_MT'].mean():,.2f} MT"
        )

        s2.metric(
            "Minimum Production",
            f"{filtered['Production_MT'].min():,.2f} MT"
        )

        s3.metric(
            "Maximum Production",
            f"{filtered['Production_MT'].max():,.2f} MT"
        )

        st.markdown("### Dataset Records")

        view = filtered[
            [
                "Province",
                "Croptype",
                "Year",
                "Quarter",
                "Production_MT"
            ]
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
# DATA MINING ANALYSIS
# =====================================================

elif page == "Data Mining Analysis":

    page_header(
        "DATA MINING",
        "Forecasting and Anomaly Detection",
        "Analyze historical production, generate forecasts, and identify unusual observations."
    )

    forecast_tab, anomaly_tab = st.tabs([
        "📈 Forecasting Analysis",
        "🔎 Anomaly Detection"
    ])

    # FORECASTING

    with forecast_tab:

        st.markdown("### Production Forecasting")

        st.info(
            "Model evaluation uses the last eight observed quarters as a test set. "
            "The selected model is then refitted using the available history."
        )

        try:

            series = quarterly_series(
                selected_crop
            )

            results, best_model, future = forecast_analysis(
                series
            )

            metrics = pd.DataFrame(
                results
            ).T

            c1, c2 = st.columns([1, 2])

            with c1:

                st.metric(
                    "Selected Model",
                    best_model
                )

                st.metric(
                    "History Available",
                    f"{len(series)} quarters"
                )

            with c2:

                st.markdown("#### Model Evaluation")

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

            st.markdown(
                "#### Forecast for the Next Four Quarters"
            )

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
                    line=dict(
                        color="#26734d",
                        width=3
                    )
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=future_dates,
                    y=future,
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(
                        color="#d1a84b",
                        width=3,
                        dash="dash"
                    )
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

    # ANOMALY DETECTION

    with anomaly_tab:

        st.markdown("### Production Anomaly Detection")

        st.info(
            "Potential anomalies are observations that differ from the estimated "
            "seasonal pattern. A flag does not explain why the change occurred."
        )

        try:

            series = quarterly_series(
                selected_crop
            )

            anomalies = anomaly_analysis(
                series
            )

            flagged = anomalies[
                anomalies["Potential Anomaly"]
            ]

            a, b, c = st.columns(3)

            a.metric(
                "Observations Analyzed",
                len(anomalies)
            )

            b.metric(
                "Potential Anomalies",
                len(flagged)
            )

            c.metric(
                "Detection Threshold",
                "±3.5"
            )

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=anomalies["Date"],
                    y=anomalies["Production_MT"],
                    mode="lines",
                    name="Production",
                    line=dict(
                        color="#26734d",
                        width=3
                    )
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

                st.markdown(
                    "### Observations Flagged for Review"
                )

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
# INTERACTIVE VISUALIZATION
# =====================================================

elif page == "Interactive Visualization":

    page_header(
        "VISUAL ANALYTICS",
        "Interactive Corn Production Visualization",
        "Compare production patterns across corn categories and selected periods."
    )

    available_crops = [
        crop for crop in [
            "Total Corn",
            "Yellow Corn",
            "White Corn"
        ]
        if crop in df["Croptype"].unique()
    ]

    selected_categories = st.multiselect(
        "Select Corn Categories to Compare",
        available_crops,
        default=available_crops
    )

    visual_data = df[
        df["Croptype"].isin(selected_categories)
        & df["Year"].between(
            year_range[0],
            year_range[1]
        )
        & df["Quarter"].isin(selected_quarters)
    ].copy()

    if visual_data.empty:

        st.warning(
            "No data available for the selected categories and filters."
        )

    else:

        annual = visual_data.groupby(
            ["Year", "Croptype"],
            as_index=False
        )["Production_MT"].sum()

        fig = px.line(
            annual,
            x="Year",
            y="Production_MT",
            color="Croptype",
            markers=True,
            title="Production Comparison by Corn Category",
            color_discrete_sequence=[
                "#26734d",
                "#e2b33c",
                "#8bbf74"
            ]
        )

        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Production (Metric Tons)"
        )

        st.plotly_chart(
            style_chart(fig, 430),
            use_container_width=True
        )

        left, right = st.columns(2)

        with left:

            qdata = visual_data.groupby(
                ["Quarter", "Croptype"],
                as_index=False
            )["Production_MT"].mean()

            qdata["Quarter"] = qdata["Quarter"].map(
                lambda q: f"Q{q}"
            )

            fig = px.bar(
                qdata,
                x="Quarter",
                y="Production_MT",
                color="Croptype",
                barmode="group",
                title="Quarterly Production Comparison"
            )

            st.plotly_chart(
                style_chart(fig, 350),
                use_container_width=True
            )

        with right:

            crop_summary = visual_data.groupby(
                "Croptype",
                as_index=False
            )["Production_MT"].sum()

            fig = px.pie(
                crop_summary,
                names="Croptype",
                values="Production_MT",
                hole=0.58,
                title="Production Share by Corn Category"
            )

            st.plotly_chart(
                style_chart(fig, 350),
                use_container_width=True
            )


# =====================================================
# INTERPRETATION AND INSIGHTS
# =====================================================

elif page == "Interpretation & Insights":

    page_header(
        "ANALYTICAL INTERPRETATION",
        "Interpretation and Insights",
        "Understand the production patterns shown by the available dataset."
    )

    if filtered.empty:

        st.warning(
            "No records match the selected filters."
        )

    else:

        annual = filtered.groupby(
            "Year"
        )["Production_MT"].sum()

        quarter = filtered.groupby(
            "Quarter"
        )["Production_MT"].mean()

        highest_year = int(
            annual.idxmax()
        )

        lowest_year = int(
            annual.idxmin()
        )

        highest_quarter = int(
            quarter.idxmax()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Highest Production Year",
            highest_year,
            f"{annual.max():,.2f} MT"
        )

        c2.metric(
            "Lowest Production Year",
            lowest_year,
            f"{annual.min():,.2f} MT"
        )

        c3.metric(
            "Highest Average Quarter",
            f"Q{highest_quarter}",
            f"{quarter.max():,.2f} MT"
        )

        st.markdown("### Data-Based Observations")

        st.markdown(f"""
        - The highest annual production within the selected period occurred in
          **{highest_year}**, with **{annual.max():,.2f} metric tons**.

        - The lowest annual production within the selected period occurred in
          **{lowest_year}**, with **{annual.min():,.2f} metric tons**.

        - The highest average production among the selected quarters was
          **Q{highest_quarter}**, with **{quarter.max():,.2f} metric tons**.

        - The selected corn category is **{selected_crop}**.
        """)

        st.markdown("### Interpretation Reminder")

        st.info(
            "These observations describe patterns in the available dataset. "
            "They do not automatically explain the causes of production increases "
            "or decreases."
        )


# =====================================================
# DECISION SUPPORT
# =====================================================

elif page == "Decision Support":

    page_header(
        "AGRICULTURAL PLANNING",
        "Decision Support",
        "Use historical patterns and analytical results as supporting information for planning."
    )

    st.markdown("### Planning Considerations")

    recommendations = [
        (
            "Review Historical Production",
            "Agricultural planners may review historical production patterns when preparing provincial agricultural plans."
        ),
        (
            "Consider Forecast Results",
            "Forecast values may serve as supplementary estimates, but should not be treated as guaranteed future production."
        ),
        (
            "Investigate Unusual Observations",
            "Potential anomalies should be reviewed with agricultural personnel before assigning causes."
        ),
        (
            "Consider Additional Information",
            "Weather, planting area, pest incidence, and other factors may be considered when reliable supporting data are available."
        ),
        (
            "Use Verified Local Records",
            "Municipal-level comparisons should only be made when complete and relevant municipal records are available."
        )
    ]

    for title, description in recommendations:

        with st.container(border=True):

            st.markdown(
                f"**{title}**"
            )

            st.write(description)

    st.caption(
        "Recommendations are general planning considerations based on the available "
        "production data. They do not establish the causes of production changes."
    )


# =====================================================
# REPORTING
# =====================================================

elif page == "Reporting":

    page_header(
        "REPORT CENTER",
        "Reports and Downloads",
        "Review the selected production records and export them for documentation."
    )

    report = filtered[
        [
            "Province",
            "Croptype",
            "Year",
            "Quarter",
            "Production_MT"
        ]
    ].copy()

    report["Quarter"] = report["Quarter"].map(
        lambda q: f"Q{q}"
    )

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Report Records",
        f"{len(report):,}"
    )

    r2.metric(
        "Corn Category",
        selected_crop
    )

    r3.metric(
        "Selected Years",
        f"{year_range[0]}–{year_range[1]}"
    )

    st.markdown("### Production Data Report")

    if report.empty:

        st.warning(
            "There are no records to include in this report."
        )

    else:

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

st.markdown("""
<p style="
    text-align:center;
    color:#829187;
    font-size:0.82rem;
">
Corn Production Time-Series Forecasting and Anomaly Detection
in Agusan del Sur · Academic Decision-Support Dashboard
</p>
""", unsafe_allow_html=True)
