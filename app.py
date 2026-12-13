
import os
import streamlit as st
import pandas as pd
import plotly.express as px

from modules.data_processing import load_data, get_data_summary
from modules.statistical_analysis import run_statistical_analysis
from modules.hotspot_detection import detect_hotspots, find_gps_columns
from modules.risk_engine import calculate_priority, explain_priority
from modules.ai_assistant import answer_question
from modules.report_generator import generate_report


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RoadGuard AI",
    page_icon="🚦",
    layout="wide"
)


# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fa;
    color: #172b4d !important;
}

.stApp p,
.stApp span,
.stApp label,
.stApp li {
    color: #243b53;
}

h1, h2, h3, h4 {
    color: #102a43 !important;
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
    padding: 30px;
    border-radius: 18px;
    color: white !important;
    margin-bottom: 22px;
}

.hero h1 {
    color: white !important;
    font-size: 35px;
    margin-bottom: 5px;
}

.hero p {
    color: #eaf6ff !important;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 13px;
    border: 1px solid #d5e0eb;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

div[data-testid="stMetric"] label {
    color: #475569 !important;
}

div[data-testid="stMetricValue"] {
    color: #102a43 !important;
}

.stTextInput input,
.stTextArea textarea {
    color: #172b4d !important;
    background-color: white !important;
}

.stButton button {
    background-color: #176b87;
    color: white !important;
    border-radius: 8px;
}

[data-testid="stDataFrame"] {
    background-color: white;
}

</style>
""", unsafe_allow_html=True)


# ---------------- DATA LOADING ----------------

@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return load_data(path)
    return None


accident_data = load_csv("data/accident_data.csv")
gps_data = load_csv("data/gps_accidents.csv")
candidate_data = load_csv("data/candidate_locations.csv")


# ---------------- HELPERS ----------------

def find_col(data, possible_names):

    if data is None:
        return None

    def normalize(name):
        return (
            str(name)
            .strip()
            .lower()
            .replace("_", "")
            .replace(" ", "")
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


def to_numeric(data, column):

    if column:
        return pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return pd.Series(dtype=float)


def chart_layout(fig):

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=15, r=15, t=55, b=15),
        font=dict(
            color="#243b53",
            size=12
        ),
        title_font=dict(
            color="#102a43",
            size=19
        ),
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    return fig


def monthly_summary(data, month_col):

    months = pd.to_numeric(
        data[month_col],
        errors="coerce"
    )

    valid = data.loc[
        months.between(1, 12)
    ].copy()

    valid["_Month_Number"] = months[
        months.between(1, 12)
    ].astype(int)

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


# ---------------- SIDEBAR ----------------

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


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>ROADGUARD AI</h1>
    <p>Intelligent Road Safety Analytics
    and Decision-Support System</p>
    <p>Multan, Pakistan | 2023–2025</p>
</div>
""", unsafe_allow_html=True)


# ---------------- DATA CHECK ----------------

if accident_data is None or accident_data.empty:

    st.error(
        "Accident dataset not found. "
        "Please check data/accident_data.csv."
    )

    st.stop()


# ---------------- COMMON COLUMNS ----------------

year_col = find_col(accident_data, ["Year"])
month_col = find_col(accident_data, ["Month"])
cause_col = find_col(accident_data, ["Cause"])
area_col = find_col(accident_data, ["Area"])

fatal_col = find_col(
    accident_data,
    ["Fatal (1/0)", "Fatal"]
)


# ==================================================
# 1. OVERVIEW DASHBOARD
# ==================================================

if page == "Overview Dashboard":

    st.subheader("Road Safety Overview")

    total = len(accident_data)

    fatal_count = 0

    if fatal_col:

        fatal_count = int(
            (
                to_numeric(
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

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Accident Records",
        f"{total:,}"
    )

    c2.metric(
        "Fatal Records",
        f"{fatal_count:,}"
    )

    c3.metric(
        "Valid GPS Dataset Rows",
        f"{gps_count:,}"
    )

    c4.metric(
        "Candidate Locations",
        f"{candidate_count:,}"
    )

    st.caption(
        "These are recorded dataset counts, "
        "not population accident rates."
    )

    st.divider()

    # YEARLY CHART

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
            color_continuous_scale="Blues",
            text="Accident Records",
            title="Year-wise Accident Comparison"
        )

        fig.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    # MONTHLY TREND

    if month_col:

        with left:

            monthly = monthly_summary(
                accident_data,
                month_col
            )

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

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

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

            fig.update_traces(
                textposition="outside"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    # CAUSE DISTRIBUTION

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

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )


# ==================================================
# 2. ACCIDENT ANALYTICS
# ==================================================

elif page == "Accident Analytics":

    st.subheader("Detailed Accident Analytics")

    left, right = st.columns(2)

    # YEAR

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

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    # MONTH

    if month_col:

        monthly = monthly_summary(
            accident_data,
            month_col
        )

        with right:

            fig = px.bar(
                monthly,
                x="Month Name",
                y="Records",
                title="Monthly Accident Distribution"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    # CAUSES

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

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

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

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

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

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    # STATISTICAL SUMMARY

    with st.expander("View Statistical Summary"):

        st.json(
            run_statistical_analysis(accident_data),
            expanded=False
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

                fig = px.scatter_map(
                    hotspots,
                    lat="latitude",
                    lon="longitude",
                    size="accident_count",
                    color="accident_count",
                    hover_data=[
                        "cluster",
                        "accident_count"
                    ],
                    zoom=8,
                    map_style="open-street-map",
                    title="DBSCAN Accident Hotspot Clusters",
                    color_continuous_scale="Reds"
                )

                fig.update_layout(
                    template="plotly_white",
                    font=dict(color="#1e293b"),
                    title_font=dict(
                        color="#102a43",
                        size=20
                    ),
                    margin=dict(
                        l=10,
                        r=10,
                        t=55,
                        b=10
                    )
                )

                # DISPLAY MAP

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Detected Hotspot Clusters")

                st.dataframe(
                    hotspots,
                    use_container_width=True,
                    hide_index=True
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

    st.subheader("Candidate Location Prioritization")

    if candidate_data is None or candidate_data.empty:

        st.warning(
            "Candidate locations dataset unavailable."
        )

    else:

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

            if score_col:

                top = priority.head(15).copy()

                rank_col = find_col(
                    top,
                    ["rank"]
                )

                if rank_col:

                    top["Candidate"] = (
                        "Location "
                        + top[rank_col].astype(str)
                    )

                else:

                    top["Candidate"] = [
                        f"Candidate {i+1}"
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

                st.plotly_chart(
                    chart_layout(fig),
                    use_container_width=True
                )

            st.subheader(
                "Priority Ranking Table"
            )

            st.dataframe(
                priority,
                use_container_width=True,
                hide_index=True
            )

            st.write(
                "Priority scoring methodology"
            )

            st.json(
                explain_priority()
            )

            st.info(
                "Priority score is a historical planning indicator, "
                "not a probability of a future accident. "
                "Locations require field inspection."
            )


# ==================================================
# 5. AI ASSISTANT
# ==================================================

elif page == "AI Assistant":

    st.subheader("RoadGuard Data Assistant")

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

                response = answer_question(
                    question,
                    accident_data,
                    gps_data,
                    candidate_data
                )

            st.markdown(
                "### RoadGuard Response"
            )

            st.success(response)

        else:

            st.warning(
                "Please enter a question."
            )

    st.caption(
        "Answers are based on available project data. "
        "This version does not claim external generative AI integration."
    )


# ==================================================
# 6. REPORTS
# ==================================================

elif page == "Reports":

    st.subheader("Download Project Reports")

    try:

        report = generate_report(
            accident_data,
            gps_data,
            candidate_data
        )

        st.download_button(
            "Download Road Safety Report",
            report,
            "RoadGuard_AI_Report.txt",
            "text/plain"
        )

    except Exception as error:

        st.error(
            f"Report generation error: {error}"
        )

    st.download_button(
        "Download Accident Dataset",
        accident_data.to_csv(
            index=False
        ).encode("utf-8"),
        "RoadGuard_Accident_Data.csv",
        "text/csv"
    )


# ==================================================
# 7. ABOUT
# ==================================================

elif page == "About":

    st.subheader("About RoadGuard AI")

    st.markdown("""
    **RoadGuard AI** is a road-safety decision-support
    prototype devel
