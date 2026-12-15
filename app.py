
import os
import streamlit as st
import pandas as pd
import plotly.express as px

from modules.data_processing import load_data
from modules.statistical_analysis import run_statistical_analysis
from modules.hotspot_detection import detect_hotspots
from modules.risk_engine import calculate_priority, explain_priority
from modules.ai_assistant import answer_question
from modules.report_generator import generate_report
from modules.auth import officer_login, officer_logout


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="RoadGuard AI",
    page_icon="🚦",
    layout="wide"
)


# ==================================================
# CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fa;
    color: #172b4d;
}

h1, h2, h3, h4 {
    color: #102a43 !important;
}

.stApp p, .stApp li, .stApp label {
    color: #243b53;
}

[data-testid="stSidebar"] {
    background-color: #102a43;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 28px;
    border-radius: 16px;
    margin-bottom: 22px;
}

.hero h1 {
    color: white !important;
    font-size: 34px;
}

.hero p {
    color: #eaf6ff !important;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #d5e0eb;
}

div[data-testid="stMetricValue"] {
    color: #102a43 !important;
}

.stTextInput input,
.stTextArea textarea {
    background-color: white !important;
    color: #172b4d !important;
}

.stButton button {
    background-color: #176b87;
    color: white !important;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# OFFICER AUTHENTICATION
# ==================================================

if not st.session_state.get("officer_logged_in", False):

    st.markdown("""
    <div class="hero">
        <h1>ROADGUARD AI</h1>
        <p>Traffic Police Officer Authentication</p>
        <p>Secure Road Safety Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    officer_login()
    st.stop()


# Logged-in officer information and logout button

with st.sidebar:

    st.title("🚦 ROADGUARD AI")
    st.caption("Road Safety Intelligence Platform")

    st.divider()

    st.write("**Officer Account**")
    st.caption(st.session_state.get("officer_email", ""))

    officer_logout()

    st.divider()


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_csv(path):

    if os.path.exists(path):
        return load_data(path)

    return None


accident_data = load_csv("data/accident_data.csv")
gps_data = load_csv("data/gps_accidents.csv")
candidate_data = load_csv("data/candidate_locations.csv")


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def find_col(data, possible_names):

    if data is None:
        return None

    def normalize(value):

        return (
            str(value)
            .strip()
            .lower()
            .replace("_", "")
            .replace(" ", "")
            .replace("(", "")
            .replace(")", "")
            .replace("/", "")
        )

    columns = {
        normalize(col): col
        for col in data.columns
    }

    for name in possible_names:

        key = normalize(name)

        if key in columns:
            return columns[key]

    return None


def numeric_series(data, column):

    if column is None:
        return pd.Series(dtype=float)

    return pd.to_numeric(
        data[column],
        errors="coerce"
    )


def chart_layout(fig):

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            color="#243b53",
            size=12
        ),
        title_font=dict(
            color="#102a43",
            size=19
        ),
        margin=dict(
            l=15,
            r=15,
            t=55,
            b=15
        )
    )

    return fig


def monthly_summary(data, month_col):

    valid = data.copy()

    valid["_Month_Number"] = pd.to_numeric(
        valid[month_col],
        errors="coerce"
    )

    valid = valid[
        valid["_Month_Number"].between(1, 12)
    ].copy()

    if valid.empty:

        return pd.DataFrame(
            columns=["Month", "Records", "Month Name"]
        )

    valid["_Month_Number"] = (
        valid["_Month_Number"].astype(int)
    )

    monthly = (
        valid.groupby("_Month_Number")
        .size()
        .reindex(range(1, 13), fill_value=0)
        .rename_axis("Month")
        .reset_index(name="Records")
    )

    month_names = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    monthly["Month Name"] = monthly["Month"].map(
        lambda x: month_names[int(x) - 1]
    )

    return monthly


def show_chart(fig):

    st.plotly_chart(
        chart_layout(fig),
        use_container_width=True
    )


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.caption("Multan, Pakistan")
st.sidebar.caption("Historical Study: 2023–2025")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Overview Dashboard",
        "Accident Analytics",
        "Hotspot Explorer",
        "Location Prioritization",
        "AI Assistant",
        "Reports",
        "About"
    ]
)


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>ROADGUARD AI</h1>
    <p>Intelligent Road Safety Analytics
    and Decision-Support System</p>
    <p>Multan, Pakistan | 2023–2025</p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# DATA VALIDATION
# ==================================================

if accident_data is None or accident_data.empty:

    st.error(
        "Accident dataset not found. "
        "Please check data/accident_data.csv."
    )

    st.stop()


# ==================================================
# COMMON DATA COLUMNS
# ==================================================

year_col = find_col(accident_data, ["Year"])
month_col = find_col(accident_data, ["Month"])
cause_col = find_col(accident_data, ["Cause"])
area_col = find_col(accident_data, ["Area"])

fatal_col = find_col(
    accident_data,
    ["Fatal (1/0)", "Fatal"]
)


# ==================================================
# OVERVIEW DASHBOARD
# ==================================================

if page == "Overview Dashboard":

    st.subheader("📊 Project Overview")

    total_records = len(accident_data)

    total_deaths = 0
    total_injured = 0

    deaths_col = find_col(accident_data, ["Died", "Deaths"])
    injured_col = find_col(accident_data, ["Injured"])

    if deaths_col:

        total_deaths = int(
            numeric_series(accident_data, deaths_col)
            .fillna(0).sum()
        )

    if injured_col:

        total_injured = int(
            numeric_series(accident_data, injured_col)
            .fillna(0).sum()
        )

    fatal_records = 0

    if fatal_col:

        fatal_values = numeric_series(
            accident_data, fatal_col
        )

        fatal_records = int(
            (fatal_values == 1).sum()
        )

    gps_records = (
        len(gps_data)
        if gps_data is not None
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Accidents", f"{total_records:,}")
    col2.metric("Fatal Records", f"{fatal_records:,}")
    col3.metric("People Injured", f"{total_injured:,}")
    col4.metric("Valid GPS Records", f"{gps_records:,}")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Accidents by Year")

        if year_col:

            yearly = (
                accident_data.groupby(year_col)
                .size()
                .reset_index(name="Accidents")
            )

            fig = px.bar(
                yearly,
                x=year_col,
                y="Accidents",
                text="Accidents",
                title="Year-wise Accident Distribution"
            )

            show_chart(fig)

        else:

            st.info("Year information is unavailable.")

    with right:

        st.markdown("### Fatal vs Non-Fatal")

        if fatal_col:

            fatal_values = numeric_series(
                accident_data, fatal_col
            )

            fatal_summary = pd.DataFrame({
                "Category": ["Fatal", "Non-Fatal"],
                "Records": [
                    int((fatal_values == 1).sum()),
                    int((fatal_values == 0).sum())
                ]
            })

            fig = px.pie(
                fatal_summary,
                names="Category",
                values="Records",
                hole=0.45,
                title="Accident Severity Distribution"
            )

            show_chart(fig)

        else:

            st.info("Fatality information is unavailable.")

    st.divider()

    st.markdown("### Key Project Findings")

    st.write(
        "This dashboard presents historical accident records "
        "and supports evidence-based road safety planning."
    )

    st.caption(
        "Recorded accident counts are not accident rates. "
        "Traffic-volume data is not currently included."
    )


# ==================================================
# ACCIDENT ANALYTICS
# ==================================================

elif page == "Accident Analytics":

    st.subheader("📈 Accident Statistical Analytics")

    results = run_statistical_analysis(accident_data)

    if isinstance(results, dict):

        st.markdown("### Statistical Summary")

        for key, value in results.items():

            if isinstance(value, (int, float, str)):

                st.write(
                    f"**{key.replace('_', ' ').title()}:** {value}"
                )

    st.divider()

    left, right = st.columns(2)

    with left:

        if month_col:

            st.markdown("### Monthly Accident Pattern")

            monthly = monthly_summary(
                accident_data, month_col
            )

            fig = px.bar(
                monthly,
                x="Month Name",
                y="Records",
                text="Records",
                title="Accidents by Month"
            )

            show_chart(fig)

    with right:

        if cause_col:

            st.markdown("### Leading Accident Causes")

            causes = (
                accident_data[cause_col]
                .fillna("Unknown")
                .value_counts()
                .head(10)
                .reset_index()
            )

            causes.columns = ["Cause", "Records"]

            fig = px.bar(
                causes,
                x="Records",
                y="Cause",
                orientation="h",
                title="Top 10 Accident Causes"
            )

            fig.update_layout(
                yaxis={"categoryorder": "total ascending"}
            )

            show_chart(fig)

    st.divider()

    if area_col:

        st.markdown("### Accident Distribution by Area")

        areas = (
            accident_data[area_col]
            .fillna("Unknown")
            .value_counts()
            .head(10)
            .reset_index()
        )

        areas.columns = ["Area", "Records"]

        fig = px.bar(
            areas,
            x="Area",
            y="Records",
            title="Top Accident Areas"
        )

        show_chart(fig)

    st.markdown("### Detailed Statistical Results")

    st.dataframe(
        accident_data.describe(include="all").T,
        use_container_width=True
    )


# ==================================================
# HOTSPOT EXPLORER
# ==================================================

elif page == "Hotspot Explorer":

    st.subheader("📍 Geographic Accident Hotspots")

    if gps_data is None or gps_data.empty:

        st.warning("GPS accident dataset is unavailable.")

    else:

        lat_col = find_col(
            gps_data, ["latitude", "lat"]
        )

        lon_col = find_col(
            gps_data, ["longitude", "lon", "lng"]
        )

        if lat_col is None or lon_col is None:

            st.error("Latitude or longitude columns not found.")

        else:

            map_data = gps_data.copy()

            map_data[lat_col] = pd.to_numeric(
                map_data[lat_col], errors="coerce"
            )

            map_data[lon_col] = pd.to_numeric(
                map_data[lon_col], errors="coerce"
            )

            map_data = map_data.dropna(
                subset=[lat_col, lon_col]
            )

            map_data = map_data[
                map_data[lat_col].between(-90, 90)
                & map_data[lon_col].between(-180, 180)
            ]

            if map_data.empty:

                st.warning("No valid GPS coordinates found.")

            else:

                st.metric(
                    "Valid GPS Accident Records",
                    f"{len(map_data):,}"
                )

                st.markdown("### Accident Location Map")

                map_data["_Map_Size"] = 1

                fig = px.scatter_map(
                    map_data,
                    lat=lat_col,
                    lon=lon_col,
                    color=(
                        find_col(map_data, ["fatal"])
                        if find_col(map_data, ["fatal"])
                        else None
                    ),
                    size="_Map_Size",
                    size_max=9,
                    zoom=10,
                    map_style="open-street-map",
                    title="Recorded Accident Locations in Multan"
                )

                show_chart(fig)

                st.caption(
                    "Each point represents a recorded accident "
                    "with valid GPS coordinates."
                )

                st.divider()

                st.markdown("### Hotspot Detection")

                eps = st.slider(
                    "Clustering distance (km)",
                    min_value=0.1,
                    max_value=2.0,
                    value=0.5,
                    step=0.1
                )

                min_samples = st.slider(
                    "Minimum accidents per cluster",
                    min_value=2,
                    max_value=15,
                    value=3
                )

                if st.button("Detect Geographic Hotspots"):

                    with st.spinner("Detecting hotspots..."):

                        try:

                            hotspots = detect_hotspots(
                                map_data,
                                eps=eps,
                                min_samples=min_samples
                            )

                            if hotspots is not None and not hotspots.empty:

                                st.success(
                                    f"{len(hotspots)} hotspot clusters identified."
                                )

                                st.dataframe(
                                    hotspots,
                                    use_container_width=True
                                )

                            else:

                                st.info(
                                    "No clusters detected with these settings. "
                                    "Try adjusting the distance or minimum records."
                                )

                        except Exception as error:

                            st.error(
                                f"Hotspot detection error: {error}"
                            )


# ==================================================
# LOCATION PRIORITIZATION
# ==================================================

elif page == "Location Prioritization":

    st.subheader("🎯 Candidate Location Prioritization")

    if candidate_data is None or candidate_data.empty:

        st.warning(
            "Candidate location dataset is unavailable."
        )

    else:

        st.write(
            "Locations are ranked using historical accident "
            "frequency, fatal records and year coverage."
        )

        try:

            ranked_data = calculate_priority(
                candidate_data.copy()
            )

            if ranked_data is None or ranked_data.empty:

                st.warning("No priority results available.")

            else:

                st.markdown("### Priority Ranking")

                st.dataframe(
                    ranked_data,
                    use_container_width=True
                )

                score_col = find_col(
                    ranked_data, ["Priority_Score"]
                )

                rank_col = find_col(
                    ranked_data, ["rank"]
                )

                if score_col:

                    chart_data = ranked_data.copy()

                    label_col = (
                        rank_col
                        if rank_col
                        else chart_data.columns[0]
                    )

                    chart_data[label_col] = (
                        chart_data[label_col].astype(str)
                    )

                    fig = px.bar(
                        chart_data.head(15),
                        x=score_col,
                        y=label_col,
                        orientation="h",
                        title="Top 15 Priority Locations",
                        text=score_col
                    )

                    fig.update_layout(
                        yaxis={"categoryorder": "total ascending"}
                    )

                    show_chart(fig)

                st.markdown("### How Priority is Calculated")

                st.info(
                    "Priority Score = 50% accident count "
                    "+ 30% fatal accident count "
                    "+ 20% year coverage."
                )

                st.caption(
                    "Priority score is a historical planning indicator, "
                    "not a prediction of future accidents."
                )

                with st.expander("Understand the Priority Method"):

                    st.write(explain_priority())

        except Exception as error:

            st.error(
                f"Priority calculation error: {error}"
            )


# ==================================================
# AI ASSISTANT
# ==================================================

elif page == "AI Assistant":

    st.subheader("🤖 RoadGuard AI Assistant")

    st.write(
        "Ask questions about the historical Multan road "
        "accident dataset, accident patterns and candidate locations."
    )

    st.info(
        "The current assistant uses local, data-grounded "
        "question-answering logic. It does not use an external LLM API."
    )

    question = st.text_input(
        "Ask your question",
        placeholder="Which year recorded the most accidents?"
    )

    if st.button("Get Answer"):

        if not question.strip():

            st.warning("Please enter a question first.")

        else:

            with st.spinner("Analysing project data..."):

                try:

                    response = answer_question(
                        question,
                        accident_data,
                        gps_data,
                        candidate_data
                    )

                    st.markdown("### Answer")

                    st.write(response)

                except Exception as error:

                    st.error(
                        f"Assistant error: {error}"
                    )


# ==================================================
# REPORTS
# ==================================================

elif page == "Reports":

    st.subheader("📄 Project Reports")

    st.write(
        "Generate a report using the available accident, "
        "GPS and candidate-location datasets."
    )

    if st.button("Generate Project Report"):

        with st.spinner("Generating report..."):

            try:

                report = generate_report(
                    accident_data,
                    gps_data,
                    candidate_data
                )

                if isinstance(report, bytes):

                    st.download_button(
                        "Download Report",
                        data=report,
                        file_name="RoadGuard_AI_Report",
                        mime="application/octet-stream"
                    )

                elif isinstance(report, str):

                    st.download_button(
                        "Download Report",
                        data=report,
                        file_name="RoadGuard_AI_Report.txt",
                        mime="text/plain"
                    )

                else:

                    st.write(report)

            except Exception as error:

                st.error(
                    f"Report generation error: {error}"
                )


# ==================================================
# ABOUT PROJECT
# ==================================================

elif page == "About":

    st.subheader("ℹ️ About RoadGuard AI")

    st.markdown("""
    ### Intelligent Road Safety Analytics and Decision-Support System

    **RoadGuard AI** is a data-driven road safety analytics
    prototype developed for Multan, Pakistan.

    ### Study Scope

    - Study period: 2023–2025
    - Total recorded accident records: 762
    - Records with valid GPS coordinates: 743
    - Candidate locations identified: 26

    ### Main Capabilities

    1. Historical accident data analysis
    2. Interactive statistical charts
    3. Geographic accident visualization
    4. Hotspot detection using clustering
    5. Candidate location prioritization
    6. Data-grounded AI assistant
    7. Project report generation

    ### Decision-Support Process

    **Accident Data → Visual Insights → Location Priority → Recommended Action**

    ### Intended Users

    - Traffic Police
    - Motorway Police
    - Local Government
    - Road Safety Authorities

    ### Important Limitation

    This prototype analyzes historical recorded data.
    It does not currently provide real-time accident detection,
    emergency dispatch or validated future accident prediction.

    Priority scores are intended to support investigation
    and planning, not replace professional decisions.
    """)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <b>ROADGUARD AI</b><br>
        <span>Data-Driven Road Safety Decision Support</span><br>
        <span>Multan, Pakistan | 2023–2025</span>
    </div>
    """,
    unsafe_allow_html=True
)
