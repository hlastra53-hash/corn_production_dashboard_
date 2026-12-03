import os
import base64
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

st.session_state.setdefault("authenticated", False)
st.session_state.setdefault("username", "")
st.session_state.setdefault("profile_photo", None)


# =====================================================
# DESIGN AND CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp { background: #f5f8f5; font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px; }

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #103522 0%, #174b31 55%, #123a28 100%);
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption { color: #ffffff !important; }

/* SIDEBAR NAVIGATION */
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px; }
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
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"], [role="option"] {
    background: #ffffff !important;
    color: #173b29 !important;
}
[role="option"]:hover { background: #e9f4ec !important; }

/* FILE UPLOADERS */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.07) !important;
    border: 1px dashed rgba(255,255,255,0.55) !important;
    border-radius: 10px !important;
    padding: 7px !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] small {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #ffffff !important;
    color: #174b31 !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] button p,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] button span {
    color: #174b31 !important;
    -webkit-text-fill-color: #174b31 !important;
}

/* LOGOUT BUTTON */
.st-key-logout_btn { width: 100%; margin-top: 5px; }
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
.st-key-logout_btn button:hover { background: #e5f1e8 !important; }

/* MAIN CONTENT */
h1, h2, h3 { color: #153f2b; font-weight: 700; }
.hero {
    background: linear-gradient(115deg, #103522, #26734d, #65a879);
    border-radius: 18px;
    padding: 30px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 { color: white !important; font-size: 2rem; margin-bottom: 8px; }
.hero p { color: #e6f4e9 !important; margin: 0; }
.feature-card {
    background: #ffffff;
    border: 1px solid #dce8de;
    border-radius: 14px;
    padding: 17px;
    min-height: 150px;
    margin-bottom: 12px;
    box-shadow: 0 3px 12px rgba(24,65,42,0.04);
}
.feature-icon { font-size: 1.7rem; margin-bottom: 5px; }
.feature-title { color: #174b31; font-weight: 800; font-size: 1rem; }
.feature-description { color: #718176; font-size: 0.82rem; margin-top: 5px; }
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
[data-testid="stMetricLabel"] { color: #718176 !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #174b31 !important; font-weight: 800; }
.stButton button, .stDownloadButton button { border-radius: 9px; font-weight: 700; }
div[data-testid="stDataFrame"] {
    border: 1px solid #e2ebe3;
    border-radius: 12px;
    overflow: hidden;
}
hr { border-color: #e2ebe3; }
/* SIDEBAR READABILITY FIX */
section[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: rgba(255,255,255,0.07) !important;
    border-color: rgba(255,255,255,0.30) !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background: #1f5a3b !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary * {
    color: #ffffff !important;
    fill: #ffffff !important;
}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #d6e9dc !important;
    opacity: 1 !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #ffffff !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] section * {
    color: #174b31 !important;
    -webkit-text-fill-color: #174b31 !important;
}
/* DESIGN: SIDEBAR AND CARDS */
.stApp { background: #f4f7f4; }
section[data-testid="stSidebar"] { background: #103522 !important; }
.side-label {
    color: #8fb59d;
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    margin: 14px 4px 6px;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { width: 100%; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
    width: 100%;
    background: transparent !important;
    border: none;
}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:only-child):not([data-testid="stMarkdownContainer"]) {
    display: none;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #ffffff !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
    color: #103522 !important;
    -webkit-text-fill-color: #103522 !important;
    font-weight: 800 !important;
}
[data-testid="stMetric"], [data-testid="stPlotlyChart"] {
    border: 1px solid #e1eae3;
    border-radius: 16px;
    overflow: hidden;
}
/* HOME LAYOUT */
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #2e8b47 !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
    color: #ffffff !important; -webkit-text-fill-color: #ffffff !important;
}
.avatar {
    width: 100px; height: 100px; border-radius: 50%; margin: 12px auto 8px;
    object-fit: cover; display: flex; align-items: center; justify-content: center;
    background: #dceadd; color: #103522; font-size: 40px; font-weight: 800;
    border: 3px solid #ffffff;
}
.who { text-align: center; color: #ffffff; line-height: 1.6; font-size: 0.82rem; }
.who b { display: block; font-size: 1.05rem; }
.banner {
    border-radius: 14px; padding: 26px 28px; margin-bottom: 16px;
    background-color: #eef5e9; background-repeat: no-repeat;
    background-position: right center; background-size: auto 100%;
}
.banner h1 { margin: 0; padding: 0; font-size: 1.9rem; color: #103522; max-width: 62%; }
.banner div { color: #1f4a33; margin-top: 4px; }
.kpi {
    background: #ffffff; border: 1px solid #e1eae3; border-radius: 14px; padding: 14px;
    display: flex; gap: 12px; align-items: center; min-height: 112px;
}
.kpi-icon {
    width: 56px; height: 56px; flex: none; border-radius: 50%; background: #1f6b45;
    display: flex; align-items: center; justify-content: center; font-size: 26px;
}
.kpi-title { font-size: 0.85rem; font-weight: 700; color: #1d2f25; }
.kpi-value { font-size: 1.25rem; font-weight: 800; color: #103522; }
.kpi-note { font-size: 0.75rem; color: #4d6456; }
.panel-head {
    background: #14502f; color: #ffffff; font-weight: 800;
    border-radius: 10px; padding: 9px 14px;
}
.reco { background: #e3efda; border-radius: 14px; padding: 16px 22px; color: #173b29; margin-top: 12px; }
/* MENU: FULL WIDTH, NO CIRCLES */
section[data-testid="stSidebar"] .st-key-main_navigation,
section[data-testid="stSidebar"] .st-key-main_navigation [data-testid="stRadio"],
section[data-testid="stSidebar"] .st-key-main_navigation [role="radiogroup"],
section[data-testid="stSidebar"] .st-key-main_navigation [role="radiogroup"] > *,
section[data-testid="stSidebar"] .st-key-main_navigation label {
    width: 100% !important;
    max-width: 100% !important;
}
section[data-testid="stSidebar"] .st-key-main_navigation label *:not(input):not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):has(~ [data-testid="stMarkdownContainer"], ~ * [data-testid="stMarkdownContainer"]) {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOGIN SYSTEM
# =====================================================

def get_login_credentials():
    try:
        return str(st.secrets["APP_USERNAME"]), str(st.secrets["APP_PASSWORD"])
    except Exception:
        return "admin", "corn1234"


def login_screen():
    st.markdown("""
    <div style="max-width:520px;margin:7vh auto 20px;text-align:center;">
        <div style="font-size:65px;">🌽</div>
        <h1 style="color:#174b31;">Corn Production Analytics</h1>
        <p style="color:#718176;">Explore, analyze, and forecast corn production data.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("login_form"):
        st.markdown("### Welcome back")
        username = st.text_input("Username", placeholder="Enter your username")
        password = st.text_input(
            "Password", type="password", placeholder="Enter your password"
        )
        submitted = st.form_submit_button(
            "Sign in", use_container_width=True, type="primary"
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
# SIDEBAR: MENU, FILTER AREA, DATA SOURCE
# =====================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;">
        <div style="font-size:1.35rem;font-weight:800;color:white;">🌽 CORN INSIGHTS</div>
        <div style="font-size:0.68rem;color:#cde2d3;letter-spacing:1px;">
            AGUSAN DEL SUR · QUARTERLY DATA
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Filled in after the photo uploader below
    profile_area = st.empty()

    nav_icons = {
        "Home": "home",
        "Dashboard Overview": "bar_chart",
        "Data Exploration": "database",
        "Data Mining Analysis": "search",
        "Interactive Visualization": "show_chart",
        "Interpretation & Insights": "lightbulb",
        "Decision Support": "handshake",
        "Reporting": "description"
    }

    page = st.radio(
        "Navigation",
        list(nav_icons),
        format_func=lambda p: f":material/{nav_icons[p]}: {p}",
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.markdown("---")
    st.markdown('<div class="side-label">FILTERS</div>', unsafe_allow_html=True)

    # Filters are placed here after the data loads
    filter_area = st.container()

    st.markdown("---")
    st.markdown('<div class="side-label">DATA SOURCE</div>', unsafe_allow_html=True)

    uploaded_data = st.file_uploader(
        "Upload cleaned PSA CSV",
        type=["csv"],
        key="dataset_upload",
        help="Expected columns: Province, Croptype, Year, Quarter, Production_MT"
    )


# =====================================================
# DATA PREPARATION
# =====================================================

@st.cache_data
def prepare_data(raw):
    df = raw.copy()
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]

    required = ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["Province"] = df["Province"].astype(str).str.strip()
    df["Croptype"] = df["Croptype"].astype(str).str.strip()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

    # Supports values such as 1, Q1, Quarter 1
    quarter_text = df["Quarter"].astype(str).str.strip().str.upper()
    df["Quarter"] = pd.to_numeric(
        quarter_text.str.extract(r"([1-4])", expand=False), errors="coerce"
    )
    df["Production_MT"] = pd.to_numeric(df["Production_MT"], errors="coerce")

    rows_before = len(df)
    df = df.dropna(subset=["Year", "Quarter", "Production_MT"]).copy()
    df = df[df["Quarter"].between(1, 4)].copy()

    if df.empty:
        raise ValueError("No valid records found in the dataset.")

    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)
    df["Croptype"] = df["Croptype"].replace({"Corn": "Total Corn"})

    df["Date"] = pd.to_datetime({
        "year": df["Year"],
        "month": df["Quarter"].map({1: 1, 2: 4, 3: 7, 4: 10}),
        "day": 1
    })
    df["Period"] = df["Year"].astype(str) + " Q" + df["Quarter"].astype(str)

    df = df.sort_values(["Croptype", "Date"]).reset_index(drop=True)
    df.attrs["rows_removed"] = rows_before - len(df)
    return df


def read_csv_file(source):
    return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")


def load_dataset(upload):
    if upload is not None:
        upload.seek(0)
        return prepare_data(read_csv_file(upload))

    csv_path = "clean_corn_agusan_del_sur_2010_2025.csv"
    if os.path.exists(csv_path):
        return prepare_data(read_csv_file(csv_path))

    return None


try:
    df = load_dataset(uploaded_data)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if df is None:
    st.warning(
        "Dataset not found. Upload your cleaned PSA CSV in the sidebar or place "
        "clean_corn_agusan_del_sur_2010_2025.csv beside app.py."
    )
    st.stop()


# =====================================================
# SIDEBAR: FILTERS
# =====================================================

with filter_area:
    crop_options = sorted(df["Croptype"].dropna().unique().tolist())
    selected_crop = st.selectbox("Corn Category", crop_options, key="crop_filter")

    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())

    if min_year == max_year:
        year_range = (min_year, max_year)
        st.caption(f"Year: {min_year}")
    else:
        year_range = st.slider(
            "Year Range", min_year, max_year, (min_year, max_year), key="year_filter"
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


# =====================================================
# SIDEBAR: PROFILE AND LOGOUT
# =====================================================

with st.sidebar:
    st.markdown("---")
    username = st.session_state.get("username", "Analyst")

    with st.expander("Change profile photo"):
        profile_photo = st.file_uploader(
            "Upload profile photo",
            type=["png", "jpg", "jpeg"],
            key="profile_photo_upload"
        )
        if profile_photo is not None:
            st.session_state["profile_photo"] = profile_photo.getvalue()

    photo = st.session_state.get("profile_photo")
    if photo:
        encoded = base64.b64encode(photo).decode()
        avatar = f'<img class="avatar" src="data:image/png;base64,{encoded}">'
    else:
        avatar = f'<div class="avatar">{username[:1].upper()}</div>'

    profile_area.markdown(
        f'{avatar}<div class="who">USER PROFILE<b>{username}</b>'
        'Agricultural Data Analyst<br>🟢 Online</div>',
        unsafe_allow_html=True
    )

    if st.button("↪  Log Out", key="logout_btn", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state.pop("username", None)
        st.session_state.pop("profile_photo", None)
        st.rerun()


# =====================================================
# FILTERED DATA
# =====================================================

filtered = df[
    (df["Croptype"] == selected_crop)
    & df["Year"].between(year_range[0], year_range[1])
    & df["Quarter"].isin(selected_quarters)
].copy()


# =====================================================
# COMMON FUNCTIONS
# =====================================================

REPORT_COLUMNS = ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
GREENS = ["#1f6b45", "#e0ac39", "#8bbf74"]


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
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans, sans-serif", color="#33483a"),
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(showgrid=False, linecolor="#dce7de"),
        yaxis=dict(gridcolor="#edf2ee", zeroline=False, linecolor="#dce7de")
    )
    return fig


def show_chart(fig, height=380):
    st.plotly_chart(style_chart(fig, height), use_container_width=True)


def table_view(data):
    view = data[REPORT_COLUMNS].copy()
    view["Quarter"] = view["Quarter"].map(lambda q: f"Q{q}")
    return view


def quarterly_series(category):
    sub = df[df["Croptype"] == category]

    # Aggregate duplicate dates before creating the time series
    series = sub.groupby("Date")["Production_MT"].sum().sort_index()

    full_index = pd.date_range(
        start=series.index.min(), end=series.index.max(), freq="QS"
    )
    series = series.reindex(full_index)

    if series.isna().any():
        series = series.interpolate(limit_direction="both")

    return series


def seasonal_naive_forecast(series, steps):
    values = list(series.astype(float).values)
    forecasts = []

    for _ in range(steps):
        prediction = values[-4] if len(values) >= 4 else values[-1]
        forecasts.append(prediction)
        values.append(prediction)

    return np.asarray(forecasts)


def fit_holt_winters(data):
    return ExponentialSmoothing(
        data,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        initialization_method="estimated"
    ).fit(optimized=True)


def forecast_analysis(series):
    series = series.dropna().astype(float)

    if len(series) < 16:
        raise ValueError("At least 16 quarterly observations are recommended.")

    train = series.iloc[:-8]
    test = series.iloc[-8:]

    scale = np.mean(np.abs(train.iloc[4:].to_numpy() - train.iloc[:-4].to_numpy()))

    def evaluate(prediction):
        mae = mean_absolute_error(test, prediction)
        return {
            "MAE": mae,
            "RMSE": np.sqrt(mean_squared_error(test, prediction)),
            "MASE": mae / scale if scale else np.nan
        }

    baseline_pred = np.tile(train.iloc[-4:].to_numpy(), 2)[:len(test)]
    results = {"Seasonal Naive": evaluate(baseline_pred)}
    best_name = "Seasonal Naive"

    try:
        prediction = fit_holt_winters(train).forecast(len(test))
        results["Holt-Winters"] = evaluate(prediction)
        if results["Holt-Winters"]["MAE"] < results["Seasonal Naive"]["MAE"]:
            best_name = "Holt-Winters"
    except Exception:
        pass

    if best_name == "Holt-Winters":
        future = fit_holt_winters(series).forecast(4).to_numpy()
    else:
        future = seasonal_naive_forecast(series, 4)

    future = np.maximum(np.asarray(future, dtype=float), 0)

    return results, best_name, future


def anomaly_analysis(series):
    series = series.dropna().astype(float)

    if len(series) < 12:
        raise ValueError("At least 12 quarterly observations are required.")

    residual = STL(series, period=4, robust=True).fit().resid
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


def analysis_summary(category):
    # Uses the full history of the category, not the year/quarter filters
    series = quarterly_series(category)
    lines, actions = [], []
    by_quarter = series.groupby(series.index.quarter).mean()
    low, high = int(by_quarter.idxmin()), int(by_quarter.idxmax())
    lines.append(
        f"Q{high} has the highest average production ({by_quarter[high]:,.2f} MT) "
        f"and Q{low} the lowest ({by_quarter[low]:,.2f} MT)."
    )
    actions.append(
        f"Prepare harvest handling and storage ahead of Q{high}, and review the "
        f"reasons for low output in Q{low} with agriculture personnel."
    )

    try:
        results, model, future = forecast_analysis(series)
        last_year = series.iloc[-4:].sum()
        change = (future.sum() - last_year) / last_year * 100 if last_year else 0
        lines.append(
            f"{model} forecasts {future.sum():,.2f} MT for the next four quarters, "
            f"{change:+.1f}% compared with the last four "
            f"(test MAE {results[model]['MAE']:,.2f} MT)."
        )
        if change < -5:
            actions.append("The forecast is lower: review support needs before the next cropping period.")
        elif change > 5:
            actions.append("The forecast is higher: check post-harvest and market capacity.")
        else:
            actions.append("The forecast is stable: continue regular quarterly monitoring.")
    except Exception as exc:
        lines.append(f"Forecast not available: {exc}")

    try:
        table = anomaly_analysis(series)
        flagged = table[table["Potential Anomaly"]]
        if flagged.empty:
            lines.append("No potential anomalies were flagged.")
        else:
            names = [f"{d.year} Q{d.quarter}" for d in flagged["Date"]]
            lines.append(f"{len(names)} potential anomalies were flagged: {', '.join(names)}.")
            actions.append(f"Verify the records and field conditions for {', '.join(names[-3:])}.")
    except Exception as exc:
        lines.append(f"Anomaly detection not available: {exc}")

    return lines, actions


def bullet_list(items):
    st.markdown("\n".join(f"- {item}" for item in items))


# =====================================================
# HOME PAGE
# =====================================================

BANNER_IMAGE = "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"
CROP_COLORS = {"Total Corn": "#14502f", "Yellow Corn": "#f5b82e", "White Corn": "#9bc86a"}


def kpi_card(column, icon, title, value, note=""):
    column.markdown(
        f'<div class="kpi"><div class="kpi-icon">{icon}</div><div>'
        f'<div class="kpi-title">{title}</div><div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div></div></div>',
        unsafe_allow_html=True
    )


def panel_head(title):
    st.markdown(f'<div class="panel-head">{title}</div>', unsafe_allow_html=True)


def yearly_change(data, how):
    # Compare the last two years only when both have the same quarters
    years = sorted(data["Year"].unique())
    if len(years) < 2 or years[-1] - years[-2] != 1:
        return ""
    last = data[data["Year"] == years[-1]]
    prev = data[data["Year"] == years[-2]]
    if set(last["Quarter"]) != set(prev["Quarter"]):
        return ""
    old = prev["Production_MT"].agg(how)
    if old == 0:
        return ""
    change = (last["Production_MT"].agg(how) - old) / old * 100
    arrow = "▲" if change >= 0 else "▼"
    return f"{arrow} {change:+.1f}% ({years[-1]} vs {years[-2]})"


if page == "Home":

    st.markdown(
        '<div class="banner" style="background-image:'
        'linear-gradient(90deg,#eef5e9 55%,rgba(238,245,233,0) 75%),'
        f'url(data:image/jpeg;base64,{BANNER_IMAGE});">'
        '<h1>🌽 Corn Production Analytics Dashboard</h1>'
        '<div>Agusan del Sur • Evidence-Based Agricultural Planning</div></div>',
        unsafe_allow_html=True
    )

    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        peak = filtered.loc[filtered["Production_MT"].idxmax()]
        peak_label = f"{int(peak['Year'])} Q{int(peak['Quarter'])}"

        c1, c2, c3, c4 = st.columns(4)
        kpi_card(c1, "🌽", "Total Production",
                 f"{filtered['Production_MT'].sum():,.2f} MT",
                 yearly_change(filtered, "sum"))
        kpi_card(c2, "📊", "Average Production",
                 f"{filtered['Production_MT'].mean():,.2f} MT",
                 yearly_change(filtered, "mean"))
        kpi_card(c3, "🏆", "Highest Production",
                 f"{peak['Production_MT']:,.2f} MT", f"({peak_label})")
        kpi_card(c4, "🗄️", "Total Records", f"{len(filtered):,}")

        all_crops = df[
            df["Year"].between(year_range[0], year_range[1])
            & df["Quarter"].isin(selected_quarters)
        ]
        # Total Corn is left out of the share to avoid double counting
        share = all_crops[all_crops["Croptype"] != "Total Corn"].groupby(
            "Croptype", as_index=False
        )["Production_MT"].sum()

        left, right = st.columns([5, 3])

        with left:
            with st.container(border=True):
                panel_head("📶 Quarterly Production Trend")
                st.caption(selected_crop)
                quarterly = filtered.groupby("Date", as_index=False)["Production_MT"].sum()
                fig = px.line(quarterly, x="Date", y="Production_MT", markers=True,
                              color_discrete_sequence=["#1f6b45"])
                fig.update_layout(xaxis_title="Year", yaxis_title="Production (MT)",
                                  yaxis_rangemode="tozero")
                show_chart(fig, 300)

        with right:
            with st.container(border=True):
                panel_head("📶 Corn Category Comparison")
                st.caption("Yellow vs White Corn")
                if share["Production_MT"].sum() > 0:
                    fig = px.pie(share, names="Croptype", values="Production_MT",
                                 hole=0.58, color="Croptype",
                                 color_discrete_map=CROP_COLORS)
                    fig.update_traces(textinfo="percent")
                    show_chart(fig, 300)
                else:
                    st.info("No category data for these filters.")

        left, right = st.columns([5, 3])

        with left:
            with st.container(border=True):
                panel_head("📶 Annual Production")
                annual = all_crops.groupby(
                    ["Year", "Croptype"], as_index=False
                )["Production_MT"].sum()
                fig = px.bar(annual, x="Year", y="Production_MT", color="Croptype",
                             barmode="group", color_discrete_map=CROP_COLORS)
                fig.update_layout(xaxis_title="Year", yaxis_title="Production (MT)",
                                  legend_title_text="")
                show_chart(fig, 280)

        with right:
            with st.container(border=True):
                panel_head("💡 Key Insights")
                st.markdown(
                    f"✅ Highest {selected_crop} production was in **{peak_label}** "
                    f"({peak['Production_MT']:,.2f} MT)."
                )
                yearly = filtered.groupby("Year")["Production_MT"].mean()
                if len(yearly) >= 2:
                    word = "higher" if yearly.iloc[-1] > yearly.iloc[0] else "lower"
                    st.markdown(
                        f"✅ Average quarterly production in **{yearly.index[-1]}** was "
                        f"**{word}** than in **{yearly.index[0]}**."
                    )
                if share["Production_MT"].sum() > 0:
                    top = share.loc[share["Production_MT"].idxmax()]
                    percent = top["Production_MT"] / share["Production_MT"].sum() * 100
                    st.markdown(
                        f"✅ {top['Croptype']} makes up **{percent:.1f}%** of "
                        "Yellow and White Corn production."
                    )

        st.markdown(
            '<div class="reco"><b>🤝 Agricultural Planning Recommendations</b><br>'
            '✅ Monitor seasonal trends for better planning.<br>'
            '✅ Prepare for potential fluctuations in production.<br>'
            '✅ Consider climate and market factors.</div>',
            unsafe_allow_html=True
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
        st.warning("No records match the selected filters.")
    else:
        peak = filtered.loc[filtered["Production_MT"].idxmax()]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Production", f"{filtered['Production_MT'].sum():,.2f} MT")
        c2.metric("Quarterly Average", f"{filtered['Production_MT'].mean():,.2f} MT")
        c3.metric("Records Displayed", f"{len(filtered):,}")
        c4.metric("Highest Quarter", f"{int(peak['Year'])} Q{int(peak['Quarter'])}")

    st.markdown("### Historical Production Trends")

    trend = df[
        df["Year"].between(year_range[0], year_range[1])
        & df["Quarter"].isin(selected_quarters)
    ]
    annual = trend.groupby(["Year", "Croptype"], as_index=False)["Production_MT"].sum()

    if not annual.empty:
        fig = px.line(
            annual, x="Year", y="Production_MT", color="Croptype",
            markers=True, color_discrete_sequence=GREENS
        )
        fig.update_traces(line_width=3, marker_size=7)
        fig.update_layout(xaxis_title="Year", yaxis_title="Production (Metric Tons)")
        show_chart(fig, 420)

    left, right = st.columns(2)

    with left:
        st.markdown("### Average Production by Quarter")
        # Uses the selected category only, so categories are not mixed
        qdata = filtered.groupby("Quarter", as_index=False)["Production_MT"].mean()
        qdata["Quarter"] = qdata["Quarter"].map(lambda q: f"Q{q}")

        if not qdata.empty:
            st.caption(selected_crop)
            fig = px.bar(
                qdata, x="Quarter", y="Production_MT",
                color_discrete_sequence=["#43865c"]
            )
            show_chart(fig, 330)

    with right:
        st.markdown("### Production by Corn Category")
        # Total Corn is left out to avoid double counting
        crop_summary = trend[trend["Croptype"] != "Total Corn"].groupby(
            "Croptype", as_index=False
        )["Production_MT"].sum()

        if not crop_summary.empty:
            st.caption("Excluding Total Corn")
            fig = px.pie(
                crop_summary, names="Croptype", values="Production_MT",
                hole=0.60, color_discrete_sequence=GREENS
            )
            fig.update_traces(textposition="inside", textinfo="percent")
            show_chart(fig, 330)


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
        st.warning("No records match the selected filters.")
    else:
        st.markdown("### Dataset Summary")

        s1, s2, s3 = st.columns(3)
        s1.metric("Mean Production", f"{filtered['Production_MT'].mean():,.2f} MT")
        s2.metric("Minimum Production", f"{filtered['Production_MT'].min():,.2f} MT")
        s3.metric("Maximum Production", f"{filtered['Production_MT'].max():,.2f} MT")

        col_a, col_b = st.columns(2)

        with col_a:
            annual = filtered.groupby("Year", as_index=False)["Production_MT"].sum()
            fig = px.bar(
                annual, x="Year", y="Production_MT",
                title=f"Annual {selected_crop} Production",
                color_discrete_sequence=["#26734d"]
            )
            show_chart(fig, 350)

        with col_b:
            qdata = filtered.groupby("Quarter", as_index=False)["Production_MT"].mean()
            qdata["Quarter"] = qdata["Quarter"].map(lambda q: f"Q{q}")
            fig = px.bar(
                qdata, x="Quarter", y="Production_MT",
                title="Average Production by Quarter",
                color_discrete_sequence=["#8bbf74"]
            )
            show_chart(fig, 350)

        st.markdown("### Production Distribution")
        fig = px.histogram(filtered, x="Production_MT", nbins=20,
                           color_discrete_sequence=["#1f6b45"])
        fig.update_layout(xaxis_title="Production (MT)", yaxis_title="Number of quarters")
        show_chart(fig, 320)

        st.markdown("### Missing-Value Analysis")
        expected = (year_range[1] - year_range[0] + 1) * len(selected_quarters)
        present = len(filtered[["Year", "Quarter"]].drop_duplicates())
        m1, m2, m3 = st.columns(3)
        m1.metric("Missing Quarters", expected - present)
        m2.metric("Invalid Rows Removed", df.attrs.get("rows_removed", 0))
        m3.metric("Zero Values", int((filtered["Production_MT"] == 0).sum()))

        st.markdown("### Dataset Records")
        view = table_view(filtered)
        st.dataframe(view, use_container_width=True, hide_index=True)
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

    forecast_tab, anomaly_tab = st.tabs(
        ["📈 Forecasting Analysis", "🔎 Anomaly Detection"]
    )

    with forecast_tab:
        st.markdown("### Production Forecasting")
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
                st.markdown("#### Model Evaluation")
                st.dataframe(metrics.round(3), use_container_width=True)

            future_dates = pd.date_range(
                start=series.index[-1] + pd.DateOffset(months=3),
                periods=4,
                freq="QS"
            )
            forecast_df = pd.DataFrame({
                "Period": [f"{d.year} Q{d.quarter}" for d in future_dates],
                "Forecasted Production (MT)": future
            })

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=series.index, y=series.values, mode="lines+markers",
                name="Historical Production",
                line=dict(color="#26734d", width=3)
            ))
            fig.add_trace(go.Scatter(
                x=future_dates, y=future, mode="lines+markers",
                name="Forecast",
                line=dict(color="#d1a84b", width=3, dash="dash")
            ))
            fig.update_layout(
                xaxis_title="Quarter", yaxis_title="Production (Metric Tons)"
            )
            show_chart(fig, 430)

            st.markdown("#### Forecast for the Next Four Quarters")
            st.dataframe(
                forecast_df.round(2), use_container_width=True, hide_index=True
            )
            st.download_button(
                "⬇ Download Forecast",
                forecast_df.to_csv(index=False).encode("utf-8"),
                "corn_production_forecast.csv",
                "text/csv"
            )
            st.caption(
                "MAE = Mean Absolute Error · RMSE = Root Mean Squared Error · "
                "MASE = Mean Absolute Scaled Error."
            )

        except Exception as exc:
            st.error(f"Forecasting analysis could not be completed: {exc}")

    with anomaly_tab:
        st.markdown("### Production Anomaly Detection")
        st.info(
            "Potential anomalies are observations that differ from the estimated "
            "seasonal pattern. A flag does not explain why the change occurred."
        )

        try:
            series = quarterly_series(selected_crop)
            anomalies = anomaly_analysis(series)
            flagged = anomalies[anomalies["Potential Anomaly"]]

            a, b, c = st.columns(3)
            a.metric("Observations Analyzed", len(anomalies))
            b.metric("Potential Anomalies", len(flagged))
            c.metric("Detection Threshold", "±3.5")

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=anomalies["Date"], y=anomalies["Production_MT"], mode="lines",
                name="Production", line=dict(color="#26734d", width=3)
            ))
            fig.add_trace(go.Scatter(
                x=flagged["Date"], y=flagged["Production_MT"], mode="markers",
                name="Potential Anomaly",
                marker=dict(size=12, color="#c58b32", symbol="diamond")
            ))
            fig.update_layout(
                xaxis_title="Quarter", yaxis_title="Production (Metric Tons)"
            )
            show_chart(fig, 420)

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
                    flagged_view.round(3), use_container_width=True, hide_index=True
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
            st.error(f"Anomaly detection could not be completed: {exc}")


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
        crop for crop in ["Total Corn", "Yellow Corn", "White Corn"]
        if crop in df["Croptype"].unique()
    ]
    selected_categories = st.multiselect(
        "Select Corn Categories to Compare",
        available_crops,
        default=available_crops
    )

    visual_data = df[
        df["Croptype"].isin(selected_categories)
        & df["Year"].between(year_range[0], year_range[1])
        & df["Quarter"].isin(selected_quarters)
    ].copy()

    if visual_data.empty:
        st.warning("No data available for the selected categories and filters.")
    else:
        annual = visual_data.groupby(
            ["Year", "Croptype"], as_index=False
        )["Production_MT"].sum()

        fig = px.line(
            annual, x="Year", y="Production_MT", color="Croptype", markers=True,
            title="Production Comparison by Corn Category",
            color_discrete_sequence=["#26734d", "#e2b33c", "#8bbf74"]
        )
        fig.update_layout(xaxis_title="Year", yaxis_title="Production (Metric Tons)")
        show_chart(fig, 430)

        left, right = st.columns(2)

        with left:
            qdata = visual_data.groupby(
                ["Quarter", "Croptype"], as_index=False
            )["Production_MT"].mean()
            qdata["Quarter"] = qdata["Quarter"].map(lambda q: f"Q{q}")
            fig = px.bar(
                qdata, x="Quarter", y="Production_MT", color="Croptype",
                barmode="group", title="Quarterly Production Comparison"
            )
            show_chart(fig, 350)

        with right:
            # Total Corn is left out to avoid double counting
            crop_summary = visual_data[
                visual_data["Croptype"] != "Total Corn"
            ].groupby("Croptype", as_index=False)["Production_MT"].sum()

            if crop_summary.empty:
                st.info("Select Yellow Corn or White Corn to see their share.")
            else:
                fig = px.pie(
                    crop_summary, names="Croptype", values="Production_MT",
                    hole=0.58, title="Production Share (excluding Total Corn)"
                )
                show_chart(fig, 350)


        st.markdown("### Drill-Down by Year")
        drill_year = st.selectbox(
            "Select a year to see its quarters",
            sorted(visual_data["Year"].unique(), reverse=True)
        )
        detail = visual_data[visual_data["Year"] == drill_year].copy()
        detail["Quarter"] = detail["Quarter"].map(lambda q: f"Q{q}")
        fig = px.bar(detail, x="Quarter", y="Production_MT", color="Croptype",
                     barmode="group", title=f"Quarterly Production in {drill_year}")
        show_chart(fig, 350)
        st.dataframe(table_view(visual_data[visual_data["Year"] == drill_year]),
                     use_container_width=True, hide_index=True)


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
        st.warning("No records match the selected filters.")
    else:
        annual = filtered.groupby("Year")["Production_MT"].sum()
        quarter = filtered.groupby("Quarter")["Production_MT"].mean()
        highest_year = int(annual.idxmax())
        lowest_year = int(annual.idxmin())
        highest_quarter = int(quarter.idxmax())

        c1, c2, c3 = st.columns(3)
        c1.metric("Highest Production Year", highest_year, f"{annual.max():,.2f} MT")
        c2.metric("Lowest Production Year", lowest_year, f"{annual.min():,.2f} MT")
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

        st.markdown("### Forecast and Anomaly Findings")
        st.caption("Based on the full history of the selected category.")
        bullet_list(analysis_summary(selected_crop)[0])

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

    st.markdown(f"### Recommended Actions for {selected_crop}")
    st.caption("Based on the full history of the selected category. For review, not final decisions.")
    bullet_list(analysis_summary(selected_crop)[1])

    st.markdown("### Planning Considerations")

    recommendations = [
        ("Review Historical Production",
         "Agricultural planners may review historical production patterns when preparing provincial agricultural plans."),
        ("Consider Forecast Results",
         "Forecast values may serve as supplementary estimates, but should not be treated as guaranteed future production."),
        ("Investigate Unusual Observations",
         "Potential anomalies should be reviewed with agricultural personnel before assigning causes."),
        ("Consider Additional Information",
         "Weather, planting area, pest incidence, and other factors may be considered when reliable supporting data are available."),
        ("Use Verified Local Records",
         "Municipal-level comparisons should only be made when complete and relevant municipal records are available.")
    ]

    for title, description in recommendations:
        with st.container(border=True):
            st.markdown(f"**{title}**")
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

    report = table_view(filtered)

    r1, r2, r3 = st.columns(3)
    r1.metric("Report Records", f"{len(report):,}")
    r2.metric("Corn Category", selected_crop)
    r3.metric("Selected Years", f"{year_range[0]}–{year_range[1]}")

    st.markdown("### Analytical Summary Report")
    findings, actions = analysis_summary(selected_crop)
    summary = "\n".join(
        ["CORN PRODUCTION ANALYTICAL SUMMARY", "Agusan del Sur",
         f"Category: {selected_crop}",
         f"Data used: {df['Year'].min()}-{df['Year'].max()} (full history)", "", "FINDINGS"]
        + [f"- {x}" for x in findings] + ["", "RECOMMENDED ACTIONS"]
        + [f"- {x}" for x in actions]
        + ["", "Forecasts are estimates. Anomaly flags do not show causes."]
    )
    st.text(summary)
    st.download_button("⬇ Download Summary Report", summary.encode("utf-8"),
                       "corn_summary_report.txt", "text/plain")

    st.markdown("### Production Data Report")

    if report.empty:
        st.warning("There are no records to include in this report.")
    else:
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download Production Data Report",
            report.to_csv(index=False).encode("utf-8"),
            "corn_production_report.csv",
            "text/csv"
        )

    st.caption("The report contains the records currently selected in the sidebar.")


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")
st.markdown("""
<p style="text-align:center;color:#829187;font-size:0.82rem;">
Corn Production Time-Series Forecasting and Anomaly Detection
in Agusan del Sur · Academic Decision-Support Dashboard
</p>
""", unsafe_allow_html=True)
