
import streamlit as st
import pandas as pd
import os

from modules.data_processing import load_data, get_data_summary
from modules.statistical_analysis import run_statistical_analysis
from modules.hotspot_detection import detect_hotspots
from modules.risk_engine import calculate_priority
from modules.ai_assistant import answer_question
from modules.report_generator import generate_report


# PAGE CONFIGURATION
st.set_page_config(
    page_title="RoadGuard AI",
    page_icon="🚦",
    layout="wide"
)

# CUSTOM STYLE
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
h1 {
    color: #12304a;
}
.metric-card {
    background-color: white;
    padding: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# PROJECT TITLE
st.title("🚦 ROADGUARD AI")
st.subheader("Intelligent Road Safety & Accident Prevention Decision-Support System")

st.markdown("""
**Purpose:** Analyze historical road accident records, identify accident
hotspots, prioritize locations for investigation, and support evidence-based
road safety decisions.

**Study Area:** Multan, Pakistan  
**Study Period:** 2023–2025
""")

st.divider()


# SIDEBAR
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Data Analysis",
        "Hotspot Detection",
        "Location Prioritization",
        "AI Assistant",
        "Reports",
        "About Project"
    ]
)


# LOAD DATA
DATA_FOLDER = "data"

accident_file = os.path.join(DATA_FOLDER, "accident_data.csv")
gps_file = os.path.join(DATA_FOLDER, "gps_accidents.csv")
candidate_file = os.path.join(DATA_FOLDER, "candidate_locations.csv")


def load_project_file(file_path):
    if os.path.exists(file_path):
        try:
            return load_data(file_path)
        except Exception as error:
            st.error(f"Could not load {file_path}: {error}")
    return None


accident_data = load_project_file(accident_file)
gps_data = load_project_file(gps_file)
candidate_data = load_project_file(candidate_file)


# DASHBOARD
if page == "Dashboard":

    st.header("Project Dashboard")

    if accident_data is not None:

        summary = get_data_summary(accident_data)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Accident Records",
            summary.get("total_records", "N/A")
        )

        col2.metric(
            "Study Years",
            "2023–2025"
        )

        col3.metric(
            "GPS Records",
            len(gps_data) if gps_data is not None else "Not Loaded"
        )

        st.subheader("Accident Dataset Preview")
        st.dataframe(accident_data.head(10), use_container_width=True)

    else:
        st.warning(
            "Accident dataset not found. Please upload accident_data.csv "
            "inside the data folder."
        )

    if candidate_data is not None:
        st.subheader("Candidate Locations")
        st.metric("Candidate Locations", len(candidate_data))


# DATA ANALYSIS
elif page == "Data Analysis":

    st.header("Statistical Analysis")

    if accident_data is not None:

        st.subheader("Dataset Overview")
        st.write(get_data_summary(accident_data))

        results = run_statistical_analysis(accident_data)

        st.subheader("Analysis Results")
        st.write(results)

    else:
        st.warning("Please add the accident dataset first.")


# HOTSPOT DETECTION
elif page == "Hotspot Detection":

    st.header("Geographical Accident Hotspots")

    if gps_data is not None:

        st.write("GPS-based accident records")
        st.metric("Valid GPS Dataset Records", len(gps_data))

        hotspots = detect_hotspots(gps_data)

        st.subheader("Detected Hotspot Results")
        st.write(hotspots)

    else:
        st.warning("GPS dataset is not available.")


# LOCATION PRIORITIZATION
elif page == "Location Prioritization":

    st.header("Candidate Location Prioritization")

    if candidate_data is not None:

        priority_results = calculate_priority(candidate_data)

        st.subheader("Priority Assessment")
        st.dataframe(priority_results, use_container_width=True)

        st.info(
            "Priority scores support investigation and planning. "
            "They are not probabilities of future accidents."
        )

    else:
        st.warning("Candidate locations dataset is not available.")


# AI ASSISTANT
elif page == "AI Assistant":

    st.header("RoadGuard AI Assistant")

    st.write(
        "Ask questions about the available road accident data "
        "and project findings."
    )

    question = st.text_area(
        "Enter your question:",
        placeholder="Example: Which accident patterns should traffic authorities investigate?"
    )

    if st.button("Ask RoadGuard AI"):

        if question.strip():

            with st.spinner("Analyzing available project information..."):

                response = answer_question(
                    question,
                    accident_data,
                    gps_data,
                    candidate_data
                )

            st.subheader("Assistant Response")
            st.write(response)

        else:
            st.warning("Please enter a question.")


# REPORTS
elif page == "Reports":

    st.header("Generate Project Report")

    if accident_data is not None:

        if st.button("Generate Report"):

            report = generate_report(
                accident_data,
                gps_data,
                candidate_data
            )

            st.download_button(
                label="Download Report",
                data=report,
                file_name="RoadGuard_AI_Report.txt",
                mime="text/plain"
            )

    else:
        st.warning("Accident dataset is required to generate a report.")


# ABOUT
elif page == "About Project":

    st.header("About RoadGuard AI")

    st.markdown("""
    ### Main Objectives

    1. Analyze historical road accident records.
    2. Identify geographical accident concentrations.
    3. Examine accident patterns and contributing factors.
    4. Prioritize candidate locations for further investigation.
    5. Provide data-grounded assistance.
    6. Support traffic authorities in road safety planning.

    ### Technologies

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - SciPy
    - Scikit-learn
    - Plotly

    ### Sustainable Development Goals

    - SDG 3: Good Health and Well-being
    - SDG 11: Sustainable Cities and Communities

    **Important:** This prototype analyzes historical records.
    It does not provide real-time accident detection or emergency dispatch.
    """)

st.divider()

st.caption("ROADGUARD AI | Data-Driven Road Safety Decision Support")
    
