"""Interactive Streamlit dashboard for historical air-quality analysis
and one-hour-ahead benzene forecasting.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Air Quality Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "dataset/original/AirQualityUCI.csv"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_PATH = PROJECT_DIR / "models/lstm_config_a.keras"
SCALER_PATH = PROJECT_DIR / "models/scalers.joblib"

TARGET = "C6H6(GT)"
FEATURES = [
    "C6H6(GT)",
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]

SENSOR_LABELS = {
    "C6H6(GT)": "Benzene (C6H6)",
    "PT08.S1(CO)": "Sensor 1 (CO)",
    "PT08.S2(NMHC)": "Sensor 2 (NMHC)",
    "PT08.S3(NOx)": "Sensor 3 (NOx)",
    "PT08.S4(NO2)": "Sensor 4 (NO2)",
    "PT08.S5(O3)": "Sensor 5 (O3)",
    "T": "Temperature",
    "RH": "Relative Humidity",
    "AH": "Absolute Humidity",
}


# ---------------------------------------------------------
# CENTRALIZED PLOTLY CHART THEME
# ---------------------------------------------------------

def apply_chart_theme(fig):
    """Apply consistent presentation styling without changing chart data."""

    existing_height = fig.layout.height

    fig.update_layout(
        template="plotly_white",
        colorway=["#087F8C", "#17365D", "#D9A441", "#548CA8", "#78909C"],
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", size=12, color="#26364A"),
        title_font=dict(family="Arial, sans-serif", size=17, color="#17365D"),
        height=existing_height if existing_height else 420,
        margin=dict(l=45, r=25, t=65, b=45),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D9E2EC",
            font=dict(size=12, color="#17365D"),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            borderwidth=0,
            font=dict(size=11),
        ),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#E8EEF4",
        linecolor="#D5DEE8",
        automargin=True,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E8EEF4",
        linecolor="#D5DEE8",
        automargin=True,
    )

    return fig


st.markdown(
    """
    <style>
    /* Main application */
    .stApp {
        background-color: #F5F8FC;
        color: #172B4D;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243E 0%, #172F4D 100%);
        border-right: 1px solid #243E5C;
    }

    section[data-testid="stSidebar"] * {
        color: #F1F5F9;
    }

    section[data-testid="stSidebar"] h1 {
        font-size: 1.35rem;
        font-weight: 750;
        letter-spacing: -0.4px;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 7px 10px;
        border-radius: 8px;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background-color: rgba(255,255,255,0.10);
    }

    /* Headings */
    h1, h2, h3 {
        color: #142B45;
        letter-spacing: -0.5px;
    }

    h1 {
        font-weight: 800;
    }

    h2, h3 {
        font-weight: 700;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2EAF2;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(20, 43, 69, 0.045);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B;
        font-size: 0.88rem;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #102A43;
        font-weight: 750;
    }

    /* Charts and content containers */
    div[data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #E6EDF5;
        border-radius: 14px;
        padding: 10px;
        box-shadow: 0 3px 12px rgba(20, 43, 69, 0.035);
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        background: #087F8C;
        color: #FFFFFF;
        border: 1px solid #087F8C;
        border-radius: 9px;
        font-weight: 600;
        padding: 0.55rem 1rem;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #066773;
        border-color: #066773;
        color: #FFFFFF;
    }

    /* Data tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #E2EAF2;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Dividers and supporting text */
    hr {
        border-color: #E2EAF2;
    }

    [data-testid="stCaptionContainer"] {
        color: #64748B;
    }
    
    /* PREMIUM UI UPGRADE V2 */

    /* Main workspace */
    .stApp {
        background: #F4F7FB;
    }

    .block-container {
        max-width: 1480px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    /* Sidebar branding */
    section[data-testid="stSidebar"] {
        background: linear-gradient(165deg, #10243E 0%, #183653 100%);
        border-right: 1px solid #263F5B;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }

    section[data-testid="stSidebar"] h1 {
        color: #FFFFFF;
        font-size: 1.28rem;
        font-weight: 750;
        letter-spacing: -0.4px;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #AFC2D6;
        line-height: 1.6;
    }

    /* Sidebar navigation */
    section[data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #C7D5E3;
        font-size: 0.85rem;
        font-weight: 650;
        margin-bottom: 0.45rem;
    }

    section[data-testid="stSidebar"] [role="radiogroup"] {
        gap: 5px;
    }

    section[data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 9px 11px;
        border-radius: 9px;
        transition: background 0.2s ease;
    }

    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255,255,255,0.09);
    }

    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(28, 185, 174, 0.19);
        border: 1px solid rgba(64, 211, 195, 0.35);
    }

    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF;
        font-weight: 700;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #142B45;
        letter-spacing: -0.45px;
    }

    h1 {
        font-weight: 800;
    }

    h2 {
        font-weight: 750;
        font-size: 1.55rem;
    }

    h3 {
        font-weight: 700;
        font-size: 1.15rem;
    }

    /* Dashboard identity header */
    .dashboard-header {
        background: linear-gradient(110deg, #FFFFFF 0%, #EDF5FA 100%);
        border: 1px solid #E1EAF2;
        border-left: 5px solid #07858C;
        border-radius: 15px;
        padding: 19px 24px;
        margin-bottom: 25px;
        box-shadow: 0 4px 16px rgba(16, 36, 62, 0.045);
    }

    .dashboard-header h1 {
        color: #142B45;
        font-size: 1.85rem;
        margin: 0 0 5px 0;
        font-weight: 800;
    }

    .dashboard-header p {
        color: #64788D;
        font-size: 0.91rem;
        margin: 0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2EAF2;
        border-radius: 13px;
        padding: 17px 19px;
        box-shadow: 0 4px 14px rgba(20, 43, 69, 0.045);
        min-height: 108px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64788D;
        font-size: 0.85rem;
        font-weight: 650;
    }

    div[data-testid="stMetricValue"] {
        color: #142B45;
        font-weight: 800;
    }

    /* Chart containers */
    div[data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #E4EBF2;
        border-radius: 13px;
        padding: 9px;
        box-shadow: 0 3px 13px rgba(20, 43, 69, 0.035);
    }

    /* Tables */
    div[data-testid="stDataFrame"] {
        background: #FFFFFF;
        border: 1px solid #E2EAF2;
        border-radius: 11px;
        overflow: hidden;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        background: #087F8C;
        color: white;
        border: 1px solid #087F8C;
        border-radius: 9px;
        font-weight: 650;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #066773;
        border-color: #066773;
        color: white;
    }

    /* Inputs */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 8px;
        border-color: #D8E2EC;
    }

    /* Supporting elements */
    hr {
        border-color: #E2EAF2;
        margin-top: 1.2rem;
        margin-bottom: 1.2rem;
    }

    [data-testid="stCaptionContainer"] {
        color: #718096;
    }

    /* Footer */
    .dashboard-footer {
        text-align: center;
        color: #8291A3;
        font-size: 0.8rem;
        padding: 15px 0 5px 0;
    }


    /* RESPONSIVE LAYOUT POLISH */

    @media (max-width: 900px) {
        .block-container {
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }

        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
            gap: 1rem;
        }

        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            min-width: calc(50% - 0.5rem);
        }
    }

    @media (max-width: 640px) {
        .block-container {
            padding: 1rem 0.8rem 2rem 0.8rem;
        }

        div[data-testid="stHorizontalBlock"] {
            gap: 0.8rem;
        }

        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            min-width: 100%;
        }

        .dashboard-header {
            padding: 15px 16px;
            margin-bottom: 18px;
        }

        .dashboard-header h1 {
            font-size: 1.45rem;
        }

        div[data-testid="stMetric"] {
            min-height: auto;
            padding: 13px 15px;
        }

        div[data-testid="stPlotlyChart"] {
            padding: 4px;
        }

        h2 {
            font-size: 1.3rem;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH, sep=";", decimal=",")
    df = df.dropna(axis=1, how="all")
    df = df.dropna(subset=["Date", "Time"]).copy()

    df["Datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H.%M.%S",
        errors="coerce",
    )

    df = df.dropna(subset=["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    for col in df.columns:
        if col not in ["Date", "Time", "Datetime"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


@st.cache_data
def load_result_csv(filename):
    path = RESULTS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_training_summary():
    path = RESULTS_DIR / "training_summary.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model_and_scalers():
    model = tf.keras.models.load_model(MODEL_PATH)
    saved = joblib.load(SCALER_PATH)
    return model, saved


def clean_measurements(df):
    """Replace the dataset's -200 missing-value marker."""
    cleaned = df.copy()
    numeric_cols = cleaned.select_dtypes(include=np.number).columns
    cleaned[numeric_cols] = cleaned[numeric_cols].replace(-200, np.nan)
    return cleaned


# ---------------------------------------------------------
# FORECASTING FUNCTIONS
# ---------------------------------------------------------

def prepare_forecast_windows(df, saved):
    features = saved["feature_names"]
    lookback = saved["lookback"]

    data = df.copy()
    data[features] = data[features].replace(-200, np.nan)

    values = data[features].to_numpy(dtype=np.float64)
    valid = np.isfinite(values).all(axis=1)

    eligible = []

    for target_idx in range(lookback, len(data)):
        start = target_idx - lookback

        if not valid[start:target_idx].all():
            continue

        times = data["Datetime"].iloc[start:target_idx + 1]
        if not (times.diff().dropna() == pd.Timedelta(hours=1)).all():
            continue

        eligible.append(target_idx)

    return data, values, eligible


def make_prediction(values, target_idx, model, saved):
    lookback = saved["lookback"]
    window = values[target_idx - lookback:target_idx]

    scaled = saved["feature_scaler"].transform(window)
    model_input = np.asarray(scaled, dtype=np.float32)[None, :, :]

    scaled_prediction = model.predict(model_input, verbose=0)
    prediction = saved["target_scaler"].inverse_transform(
        scaled_prediction
    )[0, 0]

    return float(prediction)


# ---------------------------------------------------------
# LOAD APPLICATION DATA
# ---------------------------------------------------------

try:
    raw_data = load_dataset()
    data = clean_measurements(raw_data)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

test_predictions = load_result_csv("test_predictions.csv")
validation_a = load_result_csv("validation_predictions_config_a.csv")
validation_b = load_result_csv("validation_predictions_config_b.csv")
test_metrics = load_result_csv("final_test_metrics.csv")
validation_metrics = load_result_csv("validation_comparison.csv")
baseline_metrics = load_result_csv("persistence_baseline.csv")
history_a = load_result_csv("history_config_a.csv")
history_b = load_result_csv("history_config_b.csv")
training_summary = load_training_summary()


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

st.sidebar.title("🌍 Air Quality Intelligence")
st.sidebar.caption("Historical analysis and AI forecasting")
st.sidebar.divider()

pages = [
    "Overview",
    "Historical Analysis",
    "Sensor Analytics",
    "Prediction Centre",
    "Model Performance",
    "Model Comparison",
    "Training Analysis",
    "Data Explorer",
]

page = st.sidebar.radio("Navigation", pages)

st.sidebar.divider()
st.sidebar.caption("Dataset: UCI Air Quality")
st.sidebar.caption("Period: 2004–2005")
st.sidebar.caption("Forecast horizon: One hour")
st.sidebar.caption("Model: Multivariate LSTM")

st.markdown(
    """
    <div class="dashboard-header">
        <h1>🌍 Air Quality Intelligence</h1>
        <p>
            Historical air-quality analytics and one-hour-ahead
            benzene forecasting using a multivariate LSTM model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------

if page == "Overview":
    st.header("Project Overview")
    st.write(
        "Explore historical air-quality measurements, analyze sensor "
        "relationships, and evaluate a multivariate LSTM model that "
        "predicts benzene concentration one hour ahead."
    )

    total_rows = len(data)
    total_columns = len(raw_data.columns)
    missing_target = int(data[TARGET].isna().sum())
    valid_target = int(data[TARGET].notna().sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{total_rows:,}")
    c2.metric("Dataset columns", total_columns)
    c3.metric("Valid benzene readings", f"{valid_target:,}")
    c4.metric("Missing benzene readings", f"{missing_target:,}")

    st.divider()
    st.subheader("Dataset coverage")

    c1, c2 = st.columns(2)
    c1.metric("First observation", data["Datetime"].min().strftime("%d %b %Y"))
    c2.metric("Last observation", data["Datetime"].max().strftime("%d %b %Y"))

    st.subheader("Historical benzene concentration")

    trend = data[["Datetime", TARGET]].dropna()
    fig = px.line(
        trend,
        x="Datetime",
        y=TARGET,
        title="Benzene concentration over the dataset period",
        labels={TARGET: "Benzene (µg/m³)", "Datetime": "Date and time"},
    )
    fig.update_layout(hovermode="x unified")
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Final test performance")

    if not test_metrics.empty:
        row = test_metrics.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Test MAE", f"{row['MAE']:.3f}")
        c2.metric("Test MSE", f"{row['MSE']:.3f}")
        c3.metric("Test RMSE", f"{row['RMSE']:.3f}")

    st.info(
        "The application uses historical measurements. Its selected "
        "forecast is based on the previous 24 consecutive valid hourly "
        "observations."
    )


# ---------------------------------------------------------
# PAGE 2: HISTORICAL ANALYSIS
# ---------------------------------------------------------

elif page == "Historical Analysis":
    st.header("Historical Data Analysis")
    st.write("Explore how air-quality measurements changed over time.")

    available = [
        col for col in FEATURES
        if col in data.columns and data[col].notna().any()
    ]

    selected_features = st.multiselect(
        "Choose measurements to display",
        options=available,
        default=[TARGET],
        format_func=lambda x: SENSOR_LABELS.get(x, x),
    )

    start_date, end_date = st.date_input(
        "Select date range",
        value=(data["Datetime"].min().date(), data["Datetime"].max().date()),
        min_value=data["Datetime"].min().date(),
        max_value=data["Datetime"].max().date(),
    )

    filtered = data[
        (data["Datetime"].dt.date >= start_date)
        & (data["Datetime"].dt.date <= end_date)
    ]

    if selected_features:
        plot_df = filtered[["Datetime"] + selected_features].melt(
            id_vars="Datetime",
            var_name="Measurement",
            value_name="Value",
        )
        plot_df["Measurement"] = plot_df["Measurement"].map(
            lambda x: SENSOR_LABELS.get(x, x)
        )

        fig = px.line(
            plot_df,
            x="Datetime",
            y="Value",
            color="Measurement",
            title="Selected measurements over time",
        )
        fig.update_layout(hovermode="x unified")
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least one measurement.")

    st.subheader("Benzene concentration distribution")

    benzene = filtered[TARGET].dropna()
    if not benzene.empty:
        fig = px.histogram(
            benzene,
            nbins=40,
            title="Distribution of benzene measurements",
            labels={"value": "Benzene (µg/m³)", "count": "Frequency"},
        )
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean", f"{benzene.mean():.2f}")
        c2.metric("Median", f"{benzene.median():.2f}")
        c3.metric("Minimum", f"{benzene.min():.2f}")
        c4.metric("Maximum", f"{benzene.max():.2f}")


# ---------------------------------------------------------
# PAGE 3: SENSOR ANALYTICS
# ---------------------------------------------------------

elif page == "Sensor Analytics":
    st.header("Sensor and Environmental Analytics")
    st.write(
        "Investigate relationships between benzene, sensor readings, "
        "temperature, and humidity."
    )

    sensor_data = data[FEATURES].dropna(how="all")
    correlation = sensor_data.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=[SENSOR_LABELS.get(x, x) for x in correlation.columns],
            y=[SENSOR_LABELS.get(x, x) for x in correlation.index],
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(correlation.values, 2),
            texttemplate="%{text}",
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title="Correlation matrix of model input features",
        height=650,
    )
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Benzene relationship explorer")

    relationship_feature = st.selectbox(
        "Select a variable",
        options=[x for x in FEATURES if x != TARGET],
        format_func=lambda x: SENSOR_LABELS.get(x, x),
    )

    scatter_data = data[[relationship_feature, TARGET]].dropna()

    fig = px.scatter(
        scatter_data,
        x=relationship_feature,
        y=TARGET,
        opacity=0.5,
        trendline="ols",
        title=(
            f"Benzene vs {SENSOR_LABELS.get(relationship_feature, relationship_feature)}"
        ),
        labels={
            relationship_feature: SENSOR_LABELS.get(
                relationship_feature, relationship_feature
            ),
            TARGET: "Benzene (µg/m³)",
        },
    )
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sensor summary")
    summary = sensor_data.describe().T
    summary.index = [SENSOR_LABELS.get(x, x) for x in summary.index]
    st.dataframe(summary.round(3), use_container_width=True)


# ---------------------------------------------------------
# PAGE 4: PREDICTION CENTRE
# ---------------------------------------------------------

elif page == "Prediction Centre":
    st.header("Historical Forecast Explorer")
    st.caption(
        "Explore historical one-hour-ahead benzene forecasts using "
        "the previous 24 consecutive valid hourly observations."
    )

    try:
        model, saved = load_model_and_scalers()

        if saved["target_name"] != TARGET or saved["feature_names"] != FEATURES:
            st.error("The saved model metadata does not match this application.")
            st.stop()

        forecast_data, values, eligible = prepare_forecast_windows(raw_data, saved)

        if not eligible:
            st.error("No valid historical forecasting windows were found.")
            st.stop()

        st.subheader("Select a historical forecast")

        selected_idx = st.selectbox(
            "Forecast timestamp",
            options=eligible,
            format_func=lambda i: forecast_data["Datetime"].iloc[i].strftime(
                "%d %B %Y, %H:%M"
            ),
            help="Choose an eligible historical hour to inspect its forecast.",
        )

        prediction = make_prediction(values, selected_idx, model, saved)
        selected_time = forecast_data["Datetime"].iloc[selected_idx]
        actual = forecast_data[TARGET].iloc[selected_idx]
        actual = np.nan if actual == -200 else actual

        st.divider()
        st.subheader("Forecast Results")
        st.caption(f"Selected historical hour: {selected_time}")

        with st.container(border=True):
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted benzene",
                f"{prediction:.3f} µg/m³",
            )

            if pd.notna(actual):
                c2.metric(
                    "Recorded benzene",
                    f"{actual:.3f} µg/m³",
                )
                c3.metric(
                    "Absolute error",
                    f"{abs(prediction - actual):.3f} µg/m³",
                )
            else:
                c2.metric("Recorded benzene", "Unavailable")
                c3.metric("Absolute error", "Unavailable")

        if prediction < 0:
            st.warning(
                "The model produced a negative concentration prediction. "
                "Negative benzene concentration is physically invalid."
            )

        st.divider()
        st.subheader("Historical Input Window")
        st.caption(
            "These are the 24 previous observations supplied to the model "
            "for this forecast."
        )

        lookback = saved["lookback"]
        window = forecast_data.iloc[
            selected_idx - lookback:selected_idx
        ][["Datetime"] + FEATURES].copy()

        window[FEATURES] = window[FEATURES].replace(-200, np.nan)

        with st.expander("View previous 24-hour input data"):
            st.dataframe(window, use_container_width=True)

        st.divider()
        st.subheader("Recent Historical Benzene Trend")

        trend = data[["Datetime", TARGET]].dropna().tail(500)

        fig = px.line(
            trend,
            x="Datetime",
            y=TARGET,
            title="Last 500 valid historical benzene observations",
        )

        fig.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(l=20, r=20, t=60, b=20),
            xaxis_title="Date and time",
            yaxis_title="Benzene concentration (µg/m³)",
            hovermode="x unified",
        )

        fig.update_traces(
            line=dict(width=2.5),
            hovertemplate=(
                "%{x|%d %b %Y, %H:%M}<br>"
                "Benzene: %{y:.3f} µg/m³"
                "<extra></extra>"
            ),
        )

        apply_chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    except Exception as exc:
        st.error(f"Forecasting application error: {exc}")


# PAGE 5: MODEL PERFORMANCE
# ---------------------------------------------------------

elif page == "Model Performance":
    st.header("Model Prediction Performance")
    st.write("Evaluate the selected LSTM model on held-out test predictions.")

    if test_predictions.empty:
        st.warning("Test prediction results are unavailable.")
    else:
        test = test_predictions.copy()
        test["Datetime"] = pd.to_datetime(test["Datetime"])
        test["Residual"] = test["Actual_C6H6"] - test["Predicted_C6H6"]
        test["Absolute Error"] = test["Residual"].abs()

        c1, c2, c3 = st.columns(3)
        c1.metric("Test MAE", f"{test['Absolute Error'].mean():.3f}")
        c2.metric("Test RMSE", f"{np.sqrt((test['Residual'] ** 2).mean()):.3f}")
        c3.metric("Test samples", f"{len(test):,}")

        st.subheader("Actual vs predicted benzene")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=test["Datetime"],
            y=test["Actual_C6H6"],
            mode="lines",
            name="Actual",
        ))
        fig.add_trace(go.Scatter(
            x=test["Datetime"],
            y=test["Predicted_C6H6"],
            mode="lines",
            name="Predicted",
        ))
        fig.update_layout(
            title="Actual and predicted benzene on the test set",
            xaxis_title="Date and time",
            yaxis_title="Benzene (µg/m³)",
            hovermode="x unified",
        )
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Actual vs predicted scatter plot")

        fig = px.scatter(
            test,
            x="Actual_C6H6",
            y="Predicted_C6H6",
            opacity=0.6,
            labels={
                "Actual_C6H6": "Actual benzene (µg/m³)",
                "Predicted_C6H6": "Predicted benzene (µg/m³)",
            },
            title="Prediction accuracy scatter plot",
        )

        max_value = max(
            test["Actual_C6H6"].max(),
            test["Predicted_C6H6"].max(),
        )
        fig.add_trace(go.Scatter(
            x=[0, max_value],
            y=[0, max_value],
            mode="lines",
            name="Perfect prediction",
            line={"dash": "dash"},
        ))
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Prediction residual analysis")

        c1, c2 = st.columns(2)

        with c1:
            fig = px.histogram(
                test,
                x="Residual",
                nbins=40,
                title="Distribution of prediction residuals",
            )
            apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.scatter(
                test,
                x="Predicted_C6H6",
                y="Residual",
                title="Residuals against predicted values",
                labels={"Residual": "Actual - Predicted"},
            )
            fig.add_hline(y=0, line_dash="dash")
            apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Test prediction records")
        st.dataframe(test.head(100), use_container_width=True)


# ---------------------------------------------------------
# PAGE 6: MODEL COMPARISON
# ---------------------------------------------------------

elif page == "Model Comparison":
    st.header("Model Comparison")
    st.write(
        "Compare validation performance of both LSTM configurations "
        "and test performance of Config A against the persistence baseline."
    )

    if not validation_metrics.empty:
        st.subheader("LSTM validation comparison")

        fig = go.Figure()
        for metric in ["MAE", "RMSE"]:
            fig.add_trace(go.Bar(
                x=validation_metrics["Configuration"],
                y=validation_metrics[metric],
                name=metric,
            ))

        fig.update_layout(
            barmode="group",
            title="Validation metrics: Config A vs Config B",
            yaxis_title="Error",
        )
        apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(validation_metrics, use_container_width=True)

    if not baseline_metrics.empty:
        st.subheader("Persistence baseline comparison")

        test_baseline = baseline_metrics[
            baseline_metrics["Dataset"].astype(str).str.upper() == "TEST"
        ]

        if not test_metrics.empty and not test_baseline.empty:
            comparison = pd.DataFrame({
                "Model": ["LSTM Config A", "Persistence baseline"],
                "MAE": [
                    test_metrics.iloc[0]["MAE"],
                    test_baseline.iloc[0]["MAE"],
                ],
                "RMSE": [
                    test_metrics.iloc[0]["RMSE"],
                    test_baseline.iloc[0]["RMSE"],
                ],
            })

            fig = go.Figure()
            for metric in ["MAE", "RMSE"]:
                fig.add_trace(go.Bar(
                    x=comparison["Model"],
                    y=comparison[metric],
                    name=metric,
                ))

            fig.update_layout(
                barmode="group",
                title="Test-set performance comparison",
                yaxis_title="Error",
            )
            apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(comparison, use_container_width=True)

            mae_improvement = (
                (comparison.iloc[1]["MAE"] - comparison.iloc[0]["MAE"])
                / comparison.iloc[1]["MAE"]
            ) * 100

            st.metric(
                "LSTM Config A MAE improvement over baseline",
                f"{mae_improvement:.2f}%",
            )

    st.caption(
        "Config B has validation results in the supplied project files. "
        "A Config B test score is not displayed because no corresponding "
        "test evaluation was supplied."
    )


# ---------------------------------------------------------
# PAGE 7: TRAINING ANALYSIS
# ---------------------------------------------------------

elif page == "Training Analysis":
    st.header("LSTM Training Analysis")
    st.write("Inspect training and validation learning behaviour.")

    st.subheader("Training and validation loss")

    fig = go.Figure()

    for name, history in [
        ("Config A", history_a),
        ("Config B", history_b),
    ]:
        if not history.empty:
            epochs = np.arange(1, len(history) + 1)
            fig.add_trace(go.Scatter(
                x=epochs,
                y=history["loss"],
                mode="lines",
                name=f"{name} training loss",
            ))
            fig.add_trace(go.Scatter(
                x=epochs,
                y=history["val_loss"],
                mode="lines",
                name=f"{name} validation loss",
            ))

    fig.update_layout(
        title="Training vs validation loss",
        xaxis_title="Epoch",
        yaxis_title="Loss",
    )
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Training and validation MAE")

    fig = go.Figure()

    for name, history in [
        ("Config A", history_a),
        ("Config B", history_b),
    ]:
        if not history.empty:
            epochs = np.arange(1, len(history) + 1)
            fig.add_trace(go.Scatter(
                x=epochs,
                y=history["mae"],
                mode="lines",
                name=f"{name} training MAE",
            ))
            fig.add_trace(go.Scatter(
                x=epochs,
                y=history["val_mae"],
                mode="lines",
                name=f"{name} validation MAE",
            ))

    fig.update_layout(
        title="Training vs validation MAE",
        xaxis_title="Epoch",
        yaxis_title="Scaled MAE",
    )
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Learning rate history")

    fig = go.Figure()
    for name, history in [
        ("Config A", history_a),
        ("Config B", history_b),
    ]:
        if not history.empty and "learning_rate" in history.columns:
            fig.add_trace(go.Scatter(
                x=np.arange(1, len(history) + 1),
                y=history["learning_rate"],
                mode="lines+markers",
                name=name,
            ))

    fig.update_layout(
        title="Learning rate by epoch",
        xaxis_title="Epoch",
        yaxis_title="Learning rate",
    )
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model configurations")

    if training_summary:
        rows = []
        for key, info in training_summary.items():
            config = info["configuration"]
            rows.append({
                "Model": key.upper(),
                "LSTM units": config["units"],
                "Dropout": config["dropout"],
                "Learning rate": config["learning_rate"],
                "Epochs completed": info["epochs_completed"],
                "Best epoch": info["best_epoch"],
                "Best validation loss (scaled)": info[
                    "best_validation_loss_scaled"
                ],
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ---------------------------------------------------------
# PAGE 8: DATA EXPLORER
# ---------------------------------------------------------

elif page == "Data Explorer":
    st.header("Dataset Explorer")
    st.write("Inspect and download the historical UCI Air Quality dataset.")

    st.subheader("Dataset preview")

    columns = st.multiselect(
        "Select columns",
        options=list(data.columns),
        default=["Datetime", TARGET, "T", "RH", "AH"],
    )

    if columns:
        st.dataframe(data[columns].head(500), use_container_width=True)

    st.subheader("Missing data analysis")

    missing = data.isna().sum().sort_values(ascending=False)
    missing_df = missing.reset_index()
    missing_df.columns = ["Column", "Missing values"]

    fig = px.bar(
        missing_df,
        x="Column",
        y="Missing values",
        title="Missing values by column",
    )
    apply_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Download data")

    csv_data = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned dataset CSV",
        data=csv_data,
        file_name="air_quality_cleaned_dataset.csv",
        mime="text/csv",
    )

    if not test_predictions.empty:
        prediction_csv = test_predictions.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download test predictions CSV",
            data=prediction_csv,
            file_name="air_quality_test_predictions.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()
st.caption(
    "Air Quality Forecasting | Academic project | Historical UCI dataset "
    "(2004–2005) | One-hour-ahead benzene prediction"
)
