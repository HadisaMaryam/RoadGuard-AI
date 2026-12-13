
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

st.sidebar.title("🚦 ROADGUARD AI")
st.sidebar.caption("Road Safety Intelligence Platform")
st.sidebar.divider()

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

st.sidebar.divider()
st.sidebar.caption("Multan, Pakistan")
st.sidebar.caption("Historical Study: 2023–2025")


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

year_col = find_col(
    accident_data,
    ["Year"]
)

month_col = find_col(
    accident_data,
    ["Month"]
)

cause_col = find_col(
    accident_data,
    ["Cause"]
)

area_col = find_col(
    accident_data,
    ["Area"]
)

fatal_col = find_col(
    accident_data,
    ["Fatal (1/0)", "Fatal"]
)


# ==================================================
# 1. OVERVIEW DASHBOARD
# ==================================================

if page == "Overview Dashboard":

    st.subheader("Road Safety Overview")

    total_records = len(accident_data)

    fatal_count = 0

    if fatal_col:

        fatal_count = int(
            (
                numeric_series(
                    accident_data,
                    fatal_col
                ) == 1
            ).sum()
        )

    gps_count = (
        len(gps_data)
        if gps_data is not None
        else 0
    )

    candidate_count = (
        len(candidate_data)
        if candidate_data is not None
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Accident Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Fatal Records",
        f"{fatal_count:,}"
    )

    col3.metric(
        "Valid GPS Records",
        f"{gps_count:,}"
    )

    col4.metric(
        "Candidate Locations",
        f"{candidate_count:,}"
    )

    st.caption(
        "These are recorded dataset counts, "
        "not population accident rates."
    )

    st.divider()

    # YEARLY ACCIDENT CHART

    if year_col:

        yearly = (
            accident_data.groupby(year_col)
            .size()
            .reset_index(name="Accident Records")
        )

        yearly[year_col] = yearly[year_col].astype(str)

        fig = px.bar(
            yearly,
            x=year_col,
            y="Accident Records",
            color="Accident Records",
            text="Accident Records",
            title="Year-wise Accident Comparison",
            color_continuous_scale="Blues"
        )

        fig.update_traces(
            textposition="outside"
        )

        show_chart(fig)

    left, right = st.columns(2)

    # MONTHLY TREND

    if month_col:

        with left:

            monthly = monthly_summary(
                accident_data,
                month_col
            )

            if not monthly.empty:

                fig = px.line(
                    monthly,
                    x="Month Name",
                    y="Records",
                    markers=True,
                    title="Monthly Accident Trend"
                )

                fig.update_traces(
                    line=dict(width=3),
                    marker=dict(size=8)
                )

                show_chart(fig)

    # AREA DISTRIBUTION

    if area_col:

        with right:

            area = (
                accident_data[area_col]
                .fillna("Not Recorded")
                .value_counts()
                .rename_axis("Area")
                .reset_index(name="Records")
            )

            fig = px.bar(
                area,
                x="Records",
                y="Area",
                orientation="h",
                text="Records",
                title="Accidents by Road Area"
            )

            show_chart(fig)

    # ACCIDENT CAUSES

    if cause_col:

        causes = (
            accident_data[cause_col]
            .fillna("Not Recorded")
            .value_counts()
            .head(10)
            .rename_axis("Cause")
            .reset_index(name="Records")
        )

        fig = px.bar(
            causes.sort_values("Records"),
            x="Records",
            y="Cause",
            orientation="h",
            text="Records",
            title="Top 10 Recorded Accident Causes"
        )

        show_chart(fig)


# ==================================================
# 2. ACCIDENT ANALYTICS
# ==================================================

elif page == "Accident Analytics":

    st.subheader("Detailed Accident Analytics")

    left, right = st.columns(2)

    # YEARLY DISTRIBUTION

    if year_col:

        yearly = (
            accident_data.groupby(year_col)
            .size()
            .reset_index(name="Records")
        )

        with left:

            fig = px.bar(
                yearly,
                x=year_col,
                y="Records",
                text="Records",
                title="Yearly Accident Distribution"
            )

            show_chart(fig)

    # MONTHLY DISTRIBUTION

    if month_col:

        monthly = monthly_summary(
            accident_data,
            month_col
        )

        with right:

            if not monthly.empty:

                fig = px.bar(
                    monthly,
                    x="Month Name",
                    y="Records",
                    title="Monthly Accident Distribution"
                )

                show_chart(fig)

    # ACCIDENT CAUSES

    if cause_col:

        causes = (
            accident_data[cause_col]
            .fillna("Not Recorded")
            .value_counts()
            .head(15)
            .rename_axis("Cause")
            .reset_index(name="Records")
        )

        fig = px.bar(
            causes,
            x="Records",
            y="Cause",
            orientation="h",
            title="Accident Causes"
        )

        show_chart(fig)

    # FATALITY DISTRIBUTION

    if fatal_col:

        fatal = (
            accident_data[fatal_col]
            .fillna("Not Recorded")
            .astype(str)
            .value_counts()
            .rename_axis("Outcome")
            .reset_index(name="Records")
        )

        fig = px.pie(
            fatal,
            names="Outcome",
            values="Records",
            hole=0.45,
            title="Fatal and Non-Fatal Records"
        )

        show_chart(fig)

    # AREA VS FATALITY

    if area_col and fatal_col:

        comparison = pd.crosstab(
            accident_data[area_col].fillna("Not Recorded"),
            accident_data[fatal_col].fillna("Not Recorded")
        ).reset_index()

        fig = px.bar(
            comparison,
            x=area_col,
            y=[
                col for col in comparison.columns
                if col != area_col
            ],
            barmode="group",
            title="Fatality Classification by Road Area"
        )

        show_chart(fig)

    # STATISTICAL SUMMARY

    with st.expander("View Statistical Summary"):

        try:

            summary = run_statistical_analysis(
                accident_data
            )

            st.json(
                summary,
                expanded=False
            )

        except Exception as error:

            st.error(
                f"Statistical analysis error: {error}"
            )


# ==================================================
# 3. HOTSPOT EXPLORER
# ==================================================

elif page == "Hotspot Explorer":

    st.subheader("Geographical Hotspot Analysis")

    if gps_data is None or gps_data.empty:

        st.warning(
            "GPS dataset is unavailable."
        )

    else:

        st.metric(
            "GPS Records Available",
            f"{len(gps_data):,}"
        )

        try:

            hotspots = detect_hotspots(gps_data)

            if hotspots is not None and not hotspots.empty:

                required_columns = [
                    "latitude",
                    "longitude",
                    "accident_count"
                ]

                if all(
                    col in hotspots.columns
                    for col in required_columns
                ):

                    fig = px.scatter_map(
                        hotspots,
                        lat="latitude",
                        lon="longitude",
                        size="accident_count",
                        color="accident_count",
                        hover_data=[
                            col for col in [
                                "cluster",
                                "accident_count"
                            ]
                            if col in hotspots.columns
                        ],
                        zoom=9,
                        map_style="open-street-map",
                        title="DBSCAN Accident Hotspot Clusters",
                        color_continuous_scale="Reds"
                    )

                    fig.update_layout(
                        template="plotly_white",
                        margin=dict(
                            l=10,
                            r=10,
                            t=55,
                            b=10
                        )
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.subheader(
                        "Detected Hotspot Clusters"
                    )

                    st.dataframe(
                        hotspots,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.warning(
                        "Hotspot output is missing required "
                        "latitude, longitude or accident_count columns."
                    )

            else:

                st.info(
                    "No clusters found with the current "
                    "DBSCAN parameters."
                )

        except Exception as error:

            st.error(
                f"Hotspot analysis error: {error}"
            )

        st.caption(
            "Hotspots represent historical geographical "
            "concentration, not future accident predictions."
        )


# ==================================================
# 4. LOCATION PRIORITIZATION
# ==================================================

elif page == "Location Prioritization":

    st.subheader(
        "Candidate Location Prioritization"
    )

    if candidate_data is None or candidate_data.empty:

        st.warning(
            "Candidate locations dataset unavailable."
        )

    else:

        try:

            priority = calculate_priority(
                candidate_data
            )

            if priority is not None and not priority.empty:

                score_col = find_col(
                    priority,
                    ["Priority_Score"]
                )

                level_col = find_col(
                    priority,
                    ["Priority_Level"]
                )

                rank_col = find_col(
                    priority,
                    ["rank"]
                )

                if score_col:

                    top = priority.head(15).copy()

                    if rank_col:

                        top["Candidate"] = (
                            "Location "
                            + top[rank_col].astype(str)
                        )

                    else:

                        top["Candidate"] = [
                            f"Candidate {i + 1}"
                            for i in range(len(top))
                        ]

                    fig = px.bar(
                        top.sort_values(score_col),
                        x=score_col,
                        y="Candidate",
                        color=(
                            level_col
                            if level_col
                            else score_col
                        ),
                        orientation="h",
                        title="Top 15 Priority Locations"
                    )

                    show_chart(fig)

                st.subheader(
                    "Priority Ranking Table"
                )

                st.dataframe(
                    priority,
                    use_container_width=True,
                    hide_index=True
                )

                st.write(
                    "Priority Scoring Methodology"
                )

                st.json(
                    explain_priority()
                )

                st.info(
                    "Priority score is a historical planning "
                    "indicator, not a probability of a future "
                    "accident. Locations require field inspection."
                )

            else:

                st.warning(
                    "No priority results could be generated."
                )

        except Exception as error:

            st.error(
                f"Location prioritization error: {error}"
            )


# ==================================================
# 5. AI ASSISTANT
# ==================================================

elif page == "AI Assistant":

    st.subheader(
        "RoadGuard Data Assistant"
    )

    st.write(
        "Ask questions about accident records, causes, "
        "trends, GPS data and candidate locations."
    )

    examples = [
        "Which year has the most recorded accidents?",
        "What is the most common accident cause?",
        "Which road area has the most records?",
        "How many fatal records are in the dataset?",
        "Which candidate location has the highest priority?"
    ]

    selected = st.selectbox(
        "Try a sample question",
        ["Write my own question"] + examples
    )

    question = st.text_area(
        "Enter your question",
        value=(
            ""
            if selected == "Write my own question"
            else selected
        )
    )

    if st.button(
        "Analyse Question",
        type="primary"
    ):

        if question.strip():

            with st.spinner(
                "Analysing project data..."
            ):

                try:

                    response = answer_question(
                        question,
                        accident_data,
                        gps_data,
                        candidate_data
