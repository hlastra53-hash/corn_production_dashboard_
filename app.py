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
