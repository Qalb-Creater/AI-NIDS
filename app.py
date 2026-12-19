
import time
import sys
import subprocess
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

from detection import predict_traffic


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI-NIDS | Security Center",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# SESSION STATE INITIALIZATION
# FIX FOR TIME KEY ERROR
# ==========================================

if "results" not in st.session_state:
    st.session_state["results"] = None

if "time" not in st.session_state:
    st.session_state["time"] = "Not analyzed yet"

if "filename" not in st.session_state:
    st.session_state["filename"] = "No file uploaded"


# ==========================================
# COLOURS
# ==========================================

CYAN = "#3B82F6"
GREEN = "#34D399"
RED = "#F87171"
AMBER = "#F59E0B"
PURPLE = "#60A5FA"
BLUE = "#60A5FA"

PRED_COLORS = {
    "BENIGN": GREEN,
    "ATTACK": RED
}

SEV_COLORS = {
    "High": RED,
    "Medium": AMBER,
    "Low": BLUE,
    "Safe": GREEN
}


# ==========================================
# DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
:root {
    --bg: #101114;
    --panel: #1B1D22;
    --panel-soft: #22252B;
    --border: #343840;
    --text: #F3F4F6;
    --muted: #A1A1AA;
    --accent: #3B82F6;
}

.stApp {
    background: #101114;
    color: var(--text);
}

[data-testid="stSidebar"] {
    background: #17191D;
    border-right: 1px solid #30333A;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #D4D4D8;
}

#MainMenu, footer { visibility: hidden; }

.hero {
    background: linear-gradient(115deg, #1B1D22 0%, #252A34 72%, #172B49 100%);
    border: 1px solid #343B48;
    border-left: 4px solid #3B82F6;
    border-radius: 14px;
    padding: 26px 30px;
    margin-bottom: 22px;
}

.hero h1 {
    margin: 0;
    color: #FFFFFF;
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.5px;
}

.hero p {
    margin: 7px 0 0 0;
    color: #B8C0CC;
    font-size: 14px;
}

.kpi {
    background: linear-gradient(145deg, #22252B, #191B20);
    border: 1px solid #363A43;
    border-left: 4px solid var(--c);
    border-radius: 12px;
    padding: 17px 19px;
    min-height: 112px;
}

.kpi .t {
    color: #A1A1AA;
    font-size: 11px;
    letter-spacing: 1.1px;
    text-transform: uppercase;
}

.kpi .v {
    color: #FAFAFA;
    font-size: 30px;
    font-weight: 700;
    margin-top: 5px;
}

.kpi .s { color: #9298A3; font-size: 12px; }

.card-title {
    font-size: 17px;
    font-weight: 650;
    color: #F4F4F5;
    margin: 10px 0 5px 0;
}

.badge {
    display: inline-block;
    padding: 6px 15px;
    border-radius: 7px;
    font-weight: 700;
    color: #101114;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 8px;
    border: 1px solid #3B82F6;
    transition: all 0.15s ease;
}

.stButton > button[kind="primary"] {
    background: #2563EB;
    color: #FFFFFF;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #60A5FA;
    color: #FFFFFF;
}

[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid #343840;
    border-radius: 9px;
}

hr { border-color: #343840; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def kpi(title, value, sub, color):

    return (
        f'<div class="kpi" style="--c:{color}">'
        f'<div class="t">{title}</div>'
        f'<div class="v">{value}</div>'
        f'<div class="s">{sub}</div>'
        f'</div>'
    )


def style(fig, h=340):

    fig.update_layout(
        height=h,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#D4D4D8",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.2)
    )

    fig.update_xaxes(gridcolor="#343840")
    fig.update_yaxes(gridcolor="#343840")

    return fig


def prob_column():

    return st.column_config.ProgressColumn(
        "Attack Probability",
        min_value=0,
        max_value=100,
        format="%.1f%%"
    )


# ==========================================
# LOAD MODEL AND SAMPLE DATA
# ==========================================

@st.cache_resource
def get_model():

    return joblib.load("models/random_forest_nids.joblib")


@st.cache_data
def load_sample():

    data = pd.read_csv(
        "dataset/processed/training_data.csv"
    )

    return data.sample(
        min(3000, len(data)),
        random_state=42
    ).reset_index(drop=True)


# ==========================================
# RUN AI ANALYSIS
# TIMESTAMP ISSUE FIXED HERE
# ==========================================

def run_analysis(df):

    """Analyze network traffic and save results."""

    # Clean column names
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Send traffic to the AI detection model
    results = predict_traffic(df)

    # Get attack probabilities
    probability = results["Attack_Probability"].astype(float)

    # Detection engine already returns percentages (0-100)
    results["Attack_Probability"] = probability.round(2)

    # Assign severity levels
    results["Severity"] = np.where(
        results["Prediction"] == "BENIGN",
        "Safe",
        np.where(
            probability >= 90,
            "High",
            np.where(
                probability >= 70,
                "Medium",
                "Low"
            )
        )
    )

    # Save analysis results
    st.session_state["results"] = results

    # UPDATE ANALYSIS DATE AND TIME
    st.session_state["time"] = datetime.now().strftime(
        "%d %b %Y, %H:%M"
    )

    return results


# ==========================================
# NO DATA MESSAGE
# ==========================================

def need_data():

    st.info(
        "No analysis yet. Go to Analyze Traffic and upload a CSV, "
        "or load sample data."
    )

    if st.button(
        "Load sample data",
        key="sample_" + page
    ):

        try:

            with st.spinner("Analyzing sample traffic..."):

                run_analysis(load_sample())

            st.success("Sample analysis completed!")
            st.rerun()

        except Exception as error:

            st.error(f"Analysis failed: {error}")


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("## AI-NIDS")
st.sidebar.caption("INTELLIGENT NETWORK SECURITY")

pages = [
    "Overview",
    "Analyze Traffic",
    "Live Monitoring",
    "Threat Alerts",
    "Analytics",
    "Detection Results",
    "Reports",
    "Model Information"
]

page = st.sidebar.radio(
    "NAVIGATION",
    pages
)

st.sidebar.divider()

st.sidebar.markdown("**SYSTEM STATUS**")

if Path("models/random_forest_nids.joblib").exists():

    st.sidebar.success("AI Model: Loaded")

else:

    st.sidebar.error("AI Model: Missing")

if page == "Live Monitoring":
    st.sidebar.info("Mode: Live Monitoring")
elif page == "Analyze Traffic":
    st.sidebar.info("Mode: CSV Analysis")
else:
    st.sidebar.info("Mode: AI-NIDS")
st.sidebar.caption("Random Forest Classification")

st.sidebar.divider()

st.sidebar.caption(
    "Last analysis: " + st.session_state["time"]
)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>AI-NIDS Security Center</h1>
    <p>Intelligent Network Intrusion Detection and Threat Monitoring System</p>
</div>
""", unsafe_allow_html=True)


# Get saved results
res = st.session_state["results"]


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    if res is None:

        need_data()

    else:

        total = len(res)

        attacks = int(
            (res["Prediction"] == "ATTACK").sum()
        )

        normal = total - attacks

        pct = attacks / total * 100 if total else 0

        if pct < 10:
            level, lcolor = "LOW", GREEN

        elif pct < 40:
            level, lcolor = "MEDIUM", AMBER

        else:
            level, lcolor = "HIGH", RED

        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(
            kpi("Total Flows", f"{total:,}", "records analyzed", CYAN),
            unsafe_allow_html=True
        )

        c2.markdown(
            kpi("Normal Traffic", f"{normal:,}", "classified BENIGN", GREEN),
            unsafe_allow_html=True
        )

        c3.markdown(
            kpi("Attacks Detected", f"{attacks:,}", "classified ATTACK", RED),
            unsafe_allow_html=True
        )

        c4.markdown(
            kpi(
                "Attack Rate",
                f"{pct:.1f}%",
                f"Last run: {st.session_state['time']}",
                PURPLE
            ),
            unsafe_allow_html=True
        )

        st.write("")

        left, mid, right = st.columns([1.2, 1, 1.2])

        with left:

            fig = px.pie(
                res,
                names="Prediction",
                hole=0.6,
                color="Prediction",
                color_discrete_map=PRED_COLORS,
                title="Traffic Distribution"
            )

            st.plotly_chart(
                style(fig),
                use_container_width=True
            )

        with mid:

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pct,
                    number={"suffix": "%"},
                    title={"text": "Threat Level"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": lcolor},
                        "steps": [
                            {"range": [0, 10], "color": "#14532D"},
                            {"range": [10, 40], "color": "#78350F"},
                            {"range": [40, 100], "color": "#7F1D1D"}
                        ]
                    }
                )
            )

            st.plotly_chart(
                style(gauge),
                use_container_width=True
            )

            st.markdown(
                f'<center><span class="badge" style="background:{lcolor}">'
                f'{level} THREAT</span></center>',
                unsafe_allow_html=True
            )

        with right:

            severity_data = (
                res[res["Prediction"] == "ATTACK"]["Severity"]
                .value_counts()
                .reindex(["High", "Medium", "Low"])
                .fillna(0)
                .reset_index()
            )

            severity_data.columns = ["Severity", "Count"]

            fig = px.bar(
                severity_data,
                x="Severity",
                y="Count",
                color="Severity",
                color_discrete_map=SEV_COLORS,
                title="Alert Severity"
            )

            st.plotly_chart(
                style(fig),
                use_container_width=True
            )

        st.markdown(
            '<div class="card-title">Latest High-Confidence Alerts</div>',
            unsafe_allow_html=True
        )

        top = (
            res[res["Prediction"] == "ATTACK"]
            .sort_values("Attack_Probability", ascending=False)
            .head(5)
        )

        st.dataframe(
            top[["Severity", "Attack_Probability"]],
            use_container_width=True,
            column_config={
                "Attack_Probability": prob_column()
            }
        )


# ==========================================
# ANALYZE TRAFFIC PAGE
# ==========================================

elif page == "Analyze Traffic":

    st.markdown(
        '<div class="card-title">Upload Network Traffic (CSV)</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a CIC-IDS2017-style CSV file containing "
        "the features required by the trained model."
    )

    file = st.file_uploader(
        "Choose a network traffic CSV file",
        type=["csv"]
    )

    c1, c2 = st.columns(2)

    if file is not None:

        try:

            df = pd.read_csv(
                file,
                low_memory=False
            )

            st.success(f"Selected file: {file.name}")

            st.caption(
                f"{len(df):,} rows × {len(df.columns)} columns"
            )

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            if c1.button(
                "Analyze Network Traffic",
                type="primary"
            ):

                with st.spinner(
                    "AI model is analyzing network traffic..."
                ):

                    run_analysis(df)

                    st.session_state["filename"] = file.name

                st.success("Traffic analysis completed successfully!")

                st.rerun()

        except Exception as error:

            st.error(f"Unable to read CSV file: {error}")

    if c2.button("Load Sample Data"):

        try:

            with st.spinner("Analyzing sample traffic..."):

                run_analysis(load_sample())

                st.session_state["filename"] = "Sample Dataset"

            st.success("Sample analysis completed!")
            st.rerun()

        except Exception as error:

            st.error(f"Sample analysis failed: {error}")

    # Show existing analysis
    res = st.session_state["results"]

    if res is not None:

        st.divider()

        st.subheader("Analysis Summary")

        st.write(
            "**Last analysis:** " + st.session_state["time"]
        )

        st.write(
            "**Source file:** " + st.session_state["filename"]
        )

        st.metric(
            "Total Records Analyzed",
            f"{len(res):,}"
        )

        st.markdown(
            '<div class="card-title">Monitoring Simulation</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "This feature replays previously analyzed traffic records. "
            "It is a simulation, not live packet capture."
        )

        if st.button("Start Simulation"):

            feed = st.empty()
            chart = st.empty()

            subset = res.head(300)

            for i in range(10, len(subset) + 1, 10):

                part = subset.iloc[:i]

                fig = px.area(
                    part.reset_index(),
                    x="index",
                    y="Attack_Probability",
                    title=f"Attack Probability: {i} Flows Processed"
                )

                fig.update_traces(
                    line_color=RED,
                    fillcolor="rgba(244,63,94,0.25)"
                )

                chart.plotly_chart(
                    style(fig, 300),
                    use_container_width=True
                )

                attack_count = int(
                    (part["Prediction"] == "ATTACK").sum()
                )

                feed.markdown(
                    f"**Attacks so far:**  {attack_count} "
                    f"| **Normal:**  {i - attack_count}"
                )

                time.sleep(0.15)


# ==========================================
# LIVE MONITORING PAGE
# ==========================================

elif page == "Live Monitoring":

    st.subheader("Live Network Monitoring")

    st.write(
        "Capture real network traffic and analyze it using the trained "
        "Random Forest intrusion detection model."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Capture Interface", "wlp2s0")
    c2.metric("AI Model", "Random Forest")
    c3.metric("Model Features", "78")

    st.markdown("### Monitoring pipeline")
    st.write(
        "Packet Capture → Flow Generation → Feature Conversion → AI Prediction"
    )

    st.caption(
        "Each capture runs for 10 seconds. Results are added to the live "
        "monitoring history."
    )

    if st.button("Capture and Analyze Network Traffic", type="primary"):

        with st.spinner("Capturing and analyzing network traffic..."):

            process = subprocess.run(
                [
                    sys.executable,
                    "live_monitor.py",
                    "--interface", "wlp2s0",
                    "--seconds", "10",
                    "--once"
                ],
                capture_output=True,
                text=True
            )

        if process.stdout:
            st.code(process.stdout)

        if process.returncode != 0:
            st.error("Live monitoring encountered an error.")
            if process.stderr:
                st.code(process.stderr)
        else:
            st.success("Network capture and AI analysis completed.")

    results_file = Path("captures/live_results.csv")

    if results_file.exists():

        live_data = pd.read_csv(results_file)

        if not live_data.empty:

            st.markdown("### Live Detection Results")

            total = len(live_data)
            attacks = int(
                (live_data["Prediction"] == "ATTACK").sum()
            )
            benign = int(
                (live_data["Prediction"] == "BENIGN").sum()
            )

            a, b, c = st.columns(3)
            a.metric("Total Flows", total)
            b.metric("Benign Flows", benign)
            c.metric("Detected Attacks", attacks)

            st.markdown("### Network Traffic Details")

            display_columns = [
                "Capture_Time",
                "Source IP",
                "Destination IP",
                "Source Port",
                "Destination Port",
                "Protocol",
                "Fwd Packets",
                "Bwd Packets",
                "Total Bytes",
                "Prediction",
                "Attack_Probability"
            ]

            available_columns = [
                column for column in display_columns
                if column in live_data.columns
            ]

            st.dataframe(
                live_data[available_columns].tail(100),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Protocol Distribution")

            protocol_counts = live_data["Protocol"].value_counts()

            st.bar_chart(protocol_counts)


            st.download_button(
                "Download Live Detection Results",
                data=live_data.to_csv(index=False),
                file_name="AI_NIDS_Live_Results.csv",
                mime="text/csv"
            )



# ==========================================
# THREAT ALERTS PAGE
# ==========================================

elif page == "Threat Alerts":

    if res is None:

        need_data()

    else:

        st.subheader("Security Threat Alerts")

        c1, c2 = st.columns(2)

        severity_pick = c1.multiselect(
            "Select Severity",
            ["High", "Medium", "Low"],
            default=["High", "Medium", "Low"]
        )

        min_probability = c2.slider(
            "Minimum Attack Probability (%)",
            0,
            100,
            50
        )

        alerts = res[
            (res["Prediction"] == "ATTACK")
            & (res["Severity"].isin(severity_pick))
            & (res["Attack_Probability"] >= min_probability)
        ].sort_values(
            "Attack_Probability",
            ascending=False
        )

        a, b, c = st.columns(3)

        a.markdown(
            kpi(
                " High",
                int((alerts["Severity"] == "High").sum()),
                "Probability ≥ 90%",
                RED
            ),
            unsafe_allow_html=True
        )

        b.markdown(
            kpi(
                " Medium",
                int((alerts["Severity"] == "Medium").sum()),
                "Probability 70–89.99%",
                AMBER
            ),
            unsafe_allow_html=True
        )

        c.markdown(
            kpi(
                " Low",
                int((alerts["Severity"] == "Low").sum()),
                "Probability below 70%",
                BLUE
            ),
            unsafe_allow_html=True
        )

        st.divider()

        extra = [
            column for column in [
                "Destination Port",
                "Flow Duration",
                "Total Fwd Packets"
            ]
            if column in alerts.columns
        ]

        st.dataframe(
            alerts[
                ["Severity", "Attack_Probability"] + extra
            ],
            use_container_width=True,
            height=420,
            column_config={
                "Attack_Probability": prob_column()
            }
        )

        st.download_button(
            "Download Alerts (CSV)",
            alerts.to_csv(index=False).encode("utf-8"),
            "threat_alerts.csv",
            "text/csv"
        )


# ==========================================
# ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    if res is None:

        need_data()

    else:

        st.subheader("Network Traffic Analytics")

        t1, t2, t3, t4 = st.tabs([
            "Traffic Mix",
            "Probability",
            "Timeline",
            "Feature Explorer"
        ])

        with t1:

            c1, c2 = st.columns(2)

            counts = (
                res["Prediction"]
                .value_counts()
                .reset_index()
            )

            counts.columns = ["Prediction", "Count"]

            fig1 = px.bar(
                counts,
                x="Prediction",
                y="Count",
                color="Prediction",
                text="Count",
                color_discrete_map=PRED_COLORS,
                title="Normal vs Attack Traffic"
            )

            c1.plotly_chart(
                style(fig1),
                use_container_width=True
            )

            fig2 = px.pie(
                res,
                names="Severity",
                color="Severity",
                hole=0.45,
                color_discrete_map=SEV_COLORS,
                title="Severity Breakdown"
            )

            c2.plotly_chart(
                style(fig2),
                use_container_width=True
            )

        with t2:

            c1, c2 = st.columns(2)

            fig1 = px.histogram(
                res,
                x="Attack_Probability",
                color="Prediction",
                nbins=40,
                color_discrete_map=PRED_COLORS,
                title="Attack Probability Distribution"
            )

            c1.plotly_chart(
                style(fig1),
                use_container_width=True
            )

            fig2 = px.box(
                res,
                x="Prediction",
                y="Attack_Probability",
                color="Prediction",
                color_discrete_map=PRED_COLORS,
                title="Probability by Class"
            )

            c2.plotly_chart(
                style(fig2),
                use_container_width=True
            )

        with t3:

            window_size = max(1, len(res) // 40)

            timeline = (
                res.assign(
                    Window=np.arange(len(res)) // window_size
                )
                .groupby(["Window", "Prediction"])
                .size()
                .reset_index(name="Count")
            )

            fig = px.area(
                timeline,
                x="Window",
                y="Count",
                color="Prediction",
                color_discrete_map=PRED_COLORS,
                title="Traffic Sequence"
            )

            st.plotly_chart(
                style(fig),
                use_container_width=True
            )

            st.caption(
                "This timeline groups records by their row order; "
                "it does not represent actual packet timestamps."
            )

        with t4:

            numeric_columns = [
                column
                for column in res.select_dtypes("number").columns
                if column != "Attack_Probability"
            ]

            if len(numeric_columns) >= 2:

                c1, c2 = st.columns(2)

                x = c1.selectbox(
                    "X Axis",
                    numeric_columns,
                    index=(
                        numeric_columns.index("Flow Duration")
                        if "Flow Duration" in numeric_columns
                        else 0
                    )
                )

                y = c2.selectbox(
                    "Y Axis",
                    numeric_columns,
                    index=(
                        numeric_columns.index("Total Fwd Packets")
                        if "Total Fwd Packets" in numeric_columns
                        else 1
                    )
                )

                sample = res.sample(
                    min(2000, len(res)),
                    random_state=1
                )

                fig = px.scatter(
                    sample,
                    x=x,
                    y=y,
                    color="Prediction",
                    opacity=0.7,
                    color_discrete_map=PRED_COLORS,
                    title=f"{x} vs {y}"
                )

                st.plotly_chart(
                    style(fig, 450),
                    use_container_width=True
                )

            else:

                st.warning("Not enough numeric features available.")


# ==========================================
# DETECTION RESULTS PAGE
# ==========================================

elif page == "Detection Results":

    if res is None:

        need_data()

    else:

        st.subheader("Complete Detection Results")

        pick = st.radio(
            "Show Traffic",
            ["All", "ATTACK", "BENIGN"],
            horizontal=True
        )

        if pick == "All":

            view = res

        else:

            view = res[
                res["Prediction"] == pick
            ]

        st.caption(
            f"Showing {len(view):,} of {len(res):,} records"
        )

        first_columns = [
            "Prediction",
            "Severity",
            "Attack_Probability"
        ]

        other_columns = [
            column for column in view.columns
            if column not in first_columns
        ]

        st.dataframe(
            view[first_columns + other_columns].head(2000),
            use_container_width=True,
            height=500,
            column_config={
                "Attack_Probability": prob_column()
            }
        )


# ==========================================
# REPORTS PAGE
# ==========================================

elif page == "Reports":

    if res is None:

        need_data()

    else:

        st.subheader("AI-NIDS Security Reports")

        total = len(res)

        attacks = int(
            (res["Prediction"] == "ATTACK").sum()
        )

        normal = total - attacks

        attack_rate = (
            attacks / total * 100
            if total else 0
        )

        st.write(
            "**Source file:** " + st.session_state["filename"]
        )

        st.write(
            "**Analysis time:** " + st.session_state["time"]
        )

        st.write("")

        summary = (
            "AI-NIDS DETECTION REPORT\n"
            "================================\n"
            f"Generated: {st.session_state['time']}\n"
            f"Source file: {st.session_state['filename']}\n"
            "Model: Random Forest\n"
            f"Total flows: {total}\n"
            f"Normal traffic: {normal}\n"
            f"Detected attacks: {attacks}\n"
            f"Attack rate: {attack_rate:.2f}%\n"
            f"High severity: {(res['Severity'] == 'High').sum()}\n"
            f"Medium severity: {(res['Severity'] == 'Medium').sum()}\n"
            f"Low severity: {(res['Severity'] == 'Low').sum()}\n"
            "================================\n"
        )

        st.code(summary)

        c1, c2, c3 = st.columns(3)

        c1.download_button(
            "Full Results (CSV)",
            res.to_csv(index=False).encode("utf-8"),
            "detection_results.csv",
            "text/csv"
        )

        c2.download_button(
            "Attacks Only (CSV)",
            res[
                res["Prediction"] == "ATTACK"
            ].to_csv(index=False).encode("utf-8"),
            "attacks_only.csv",
            "text/csv"
        )

        c3.download_button(
            "Summary Report (TXT)",
            summary.encode("utf-8"),
            "summary_report.txt",
            "text/plain"
        )


# ==========================================
# MODEL INFORMATION PAGE
# ==========================================

elif page == "Model Information":

    st.subheader("AI Model Information")

    try:

        saved = get_model()

        model = saved["model"]
        features = saved["features"]

        # Initial model evaluation results
        tn, fp, fn, tp = 12165, 28, 21, 5757

        accuracy = (
            (tn + tp) / (tn + fp + fn + tp)
        ) * 100

        precision = (
            tp / (tp + fp)
        ) * 100

        recall = (
            tp / (tp + fn)
        ) * 100

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(
            kpi("Accuracy", f"{accuracy:.2f}%", "test set", GREEN),
            unsafe_allow_html=True
        )

        c2.markdown(
            kpi("Precision", f"{precision:.2f}%", "attack class", CYAN),
            unsafe_allow_html=True
        )

        c3.markdown(
            kpi("Recall", f"{recall:.2f}%", "attack class", PURPLE),
            unsafe_allow_html=True
        )

        c4.markdown(
            kpi("F1-Score", f"{f1:.2f}%", "balance of both", AMBER),
            unsafe_allow_html=True
        )

        st.write("")

        left, right = st.columns(2)

        confusion_matrix = px.imshow(
            [[tn, fp], [fn, tp]],
            text_auto=True,
            x=["Pred BENIGN", "Pred ATTACK"],
            y=["Actual BENIGN", "Actual ATTACK"],
            color_continuous_scale="Tealgrn",
            title="Confusion Matrix"
        )

        left.plotly_chart(
            style(confusion_matrix, 380),
            use_container_width=True
        )

        importance = (
            pd.Series(
                model.feature_importances_,
                index=features
            )
            .nlargest(12)
            .sort_values()
        )

        feature_chart = px.bar(
            importance,
            orientation="h",
            title="Top 12 Important Features",
            color=importance.values,
            color_continuous_scale="Plasma"
        )

        feature_chart.update_layout(
            coloraxis_showscale=False,
            showlegend=False
        )

        right.plotly_chart(
            style(feature_chart, 380),
            use_container_width=True
        )

        st.markdown(
            f"**Algorithm:** Random Forest "
            f"({model.n_estimators} trees)  |  "
            f"**Features:** {len(features)}  |  "
            f"**Dataset:** CIC-IDS2017  |  "
            f"**Split:** 80% training / 20% testing"
        )

        st.caption(
            "These evaluation results come from the initial random "
            "train/test split. Performance on unseen networks may differ."
        )

    except Exception as error:

        st.error(
            f"Unable to load model information: {error}"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-NIDS | Intelligent Network Intrusion Detection "
    "and Threat Monitoring System"
)

st.caption(
    "Developed as an AI and Network Security project."
)
