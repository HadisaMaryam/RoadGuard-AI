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
from modules.database import register_accident, get_registered_accidents
from modules.prediction_engine import (
    train_prediction_model,
    predict_accident_severity,
)

# =========================================================
# PAGE CONFIGURATION AND DESIGN
# =========================================================
st.set_page_config(
    page_title="RoadGuard AI",
    page_icon="🚦",
    layout="wide",
)

st.markdown("""
<style>
.stApp {background-color:#f3f6fa;color:#172b4d;}
h1,h2,h3,h4 {color:#102a43 !important;}
.stApp p,.stApp li,.stApp label {color:#243b53;}
[data-testid="stSidebar"] {background-color:#102a43;}
[data-testid="stSidebar"] * {color:white !important;}
.block-container {padding-top:1.5rem;max-width:1450px;}
.hero {
    background:linear-gradient(120deg,#102a43,#176b87);
    padding:26px;border-radius:16px;margin-bottom:20px;
}
.hero h1 {color:white !important;font-size:34px;}
.hero p {color:#eaf6ff !important;font-size:16px;}
div[data-testid="stMetric"] {
    background:white;padding:14px;border-radius:12px;
    border:1px solid #d5e0eb;
}
div[data-testid="stMetricValue"] {color:#102a43 !important;}
.stTextInput input,.stTextArea textarea {
    background:white !important;color:#172b4d !important;
}
.stButton button {
    background:#176b87;color:white !important;border-radius:8px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# OFFICER LOGIN
# =========================================================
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

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.title("🚦 ROADGUARD AI")
    st.caption("Road Safety Intelligence Platform")
    st.divider()
    st.write("**Officer Account**")
    st.caption(st.session_state.get("officer_email", ""))
    officer_logout()
    st.divider()
    st.caption("Multan, Pakistan")
    st.caption("Historical Study: 2023–2025")

    page = st.radio(
        "MAIN MENU",
        [
            "Overview Dashboard",
            "Accident Analytics",
            "Hotspot Explorer",
            "Location Prioritization",
            "Accident Prediction",
            "Accident Registration",
            "Registered Accidents",
            "AI Assistant",
            "Reports",
            "About",
        ],
    )

# =========================================================
# DATA LOADING
# =========================================================
@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return load_data(path)
    return None

accident_data = load_csv("data/accident_data.csv")
gps_data = load_csv("data/gps_accidents.csv")
candidate_data = load_csv("data/candidate_locations.csv")

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def find_col(data, possible_names):
    if data is None:
        return None

    def normalize(value):
        return (
            str(value).strip().lower()
            .replace("_", "").replace(" ", "")
            .replace("(", "").replace(")", "")
            .replace("/", "")
        )

    columns = {normalize(col): col for col in data.columns}
    for name in possible_names:
        key = normalize(name)
        if key in columns:
            return columns[key]
    return None


def numeric_series(data, column):
    if data is None or column is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(data[column], errors="coerce")


def chart_layout(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#243b53", size=12),
        title_font=dict(color="#102a43", size=19),
        margin=dict(l=15, r=15, t=55, b=15),
    )
    return fig


def show_chart(fig):
    st.plotly_chart(chart_layout(fig), use_container_width=True)


def monthly_summary(data, month_col):
    valid = data.copy()
    valid["_Month_Number"] = pd.to_numeric(
        valid[month_col], errors="coerce"
    )
    valid = valid[valid["_Month_Number"].between(1, 12)].copy()
    if valid.empty:
        return pd.DataFrame(columns=["Month", "Records", "Month Name"])

    valid["_Month_Number"] = valid["_Month_Number"].astype(int)
    monthly = (
        valid.groupby("_Month_Number").size()
        .reindex(range(1, 13), fill_value=0)
        .rename_axis("Month").reset_index(name="Records")
    )
    names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]
    monthly["Month Name"] = monthly["Month"].map(
        lambda value: names[int(value) - 1]
    )
    return monthly


@st.cache_resource(show_spinner=False)
def get_prediction_model(data):
    # The historical data is cached by Streamlit; the trained pipeline
    # is cached as a resource to avoid retraining on every form submission.
    return train_prediction_model(data)


def safe_options(data, column, fallback):
    if column not in data.columns:
        return fallback
    values = (
        data[column].dropna().astype(str).str.strip()
        .replace("", pd.NA).dropna().unique().tolist()
    )
    return sorted(values) if values else fallback


# =========================================================
# COMMON HEADER AND DATA COLUMNS
# =========================================================
st.markdown("""
<div class="hero">
  <h1>ROADGUARD AI</h1>
  <p>Intelligent Road Safety Analytics and Decision-Support System</p>
  <p>Multan, Pakistan | Historical Study: 2023–2025</p>
</div>
""", unsafe_allow_html=True)

year_col = find_col(accident_data, ["Year"])
month_col = find_col(accident_data, ["Month"])
cause_col = find_col(accident_data, ["Cause"])
area_col = find_col(accident_data, ["Area"])
fatal_col = find_col(accident_data, ["Fatal (1/0)", "Fatal"])

# =========================================================
# ACCIDENT REGISTRATION
# =========================================================
if page == "Accident Registration":
    st.subheader("📝 New Accident Registration")
    st.write(
        "Enter verified information from the accident report. "
        "Do not guess missing details."
    )

    with st.form("accident_registration_form"):
        st.markdown("### 1. Accident Information")
        c1, c2 = st.columns(2)
        with c1:
            accident_date = st.date_input("Accident Date")
            accident_time = st.time_input("Accident Time")
            location = st.text_input(
                "Accident Location *",
                placeholder="e.g. Bosan Road, Multan"
            )
            area = st.text_input("Area / Police Station")
        with c2:
            accident_type = st.selectbox(
                "Accident Type *",
                [
                    "Collision", "Over Speeding", "Motorcycle Accident",
                    "Pedestrian Accident", "Vehicle Rollover",
                    "Hit and Run", "Other"
                ],
            )
            reported_cause = st.selectbox(
                "Reported Cause",
                [
                    "Over Speeding", "Blind Road Crossing", "Wrong Turning",
                    "Carelessness", "Reckless Driving", "Road Condition",
                    "Weather", "Unknown", "Other"
                ],
            )
            severity = st.selectbox(
                "Accident Severity",
                ["Property Damage", "Injury", "Fatal"],
            )

        st.divider()
        st.markdown("### 2. Casualty and Vehicle Details")
        c3, c4, c5 = st.columns(3)
        with c3:
            injured = st.number_input("People Injured", min_value=0, value=0, step=1)
        with c4:
            deaths = st.number_input("Deaths", min_value=0, value=0, step=1)
        with c5:
            vehicles = st.number_input("Vehicles Involved", min_value=1, value=1, step=1)

        st.divider()
        st.markdown("### 3. Geographic Information")
        gps_available = st.checkbox("I have verified GPS coordinates")
        latitude = None
        longitude = None
        if gps_available:
            g1, g2 = st.columns(2)
            with g1:
                latitude = st.number_input(
                    "Latitude", min_value=-90.0, max_value=90.0,
                    value=30.1575, format="%.6f"
                )
            with g2:
                longitude = st.number_input(
                    "Longitude", min_value=-180.0, max_value=180.0,
                    value=71.5249, format="%.6f"
                )

        st.divider()
        st.markdown("### 4. Environmental Details")
        e1, e2 = st.columns(2)
        with e1:
            weather = st.selectbox(
                "Weather Condition",
                ["Unknown", "Clear", "Rainy", "Foggy", "Dusty", "Other"],
            )
        with e2:
            road_condition = st.selectbox(
                "Road Condition",
                [
                    "Unknown", "Good", "Damaged", "Wet",
                    "Under Construction", "Other"
                ],
            )
        remarks = st.text_area("Additional Remarks")
        submitted = st.form_submit_button(
            "Submit Accident Record", use_container_width=True
        )

    if submitted:
        if not location.strip():
            st.error("Please enter the accident location.")
        elif severity == "Fatal" and deaths == 0:
            st.error("Fatal severity requires at least one recorded death.")
        elif deaths > 0 and severity != "Fatal":
            st.error("If deaths are recorded, severity must be Fatal.")
        else:
            record = {
                "accident_date": accident_date.isoformat(),
                "accident_time": accident_time.strftime("%H:%M:%S"),
                "location": location.strip(),
                "area": area.strip() or None,
                "accident_type": accident_type,
                "reported_cause": reported_cause,
                "severity": severity,
                "fatality": deaths > 0,
                "injured": int(injured),
                "deaths": int(deaths),
                "vehicles": int(vehicles),
                "latitude": latitude if gps_available else None,
                "longitude": longitude if gps_available else None,
                "weather": weather,
                "road_condition": road_condition,
                "remarks": remarks.strip() or None,
            }
            with st.spinner("Saving accident record..."):
                result = register_accident(record)

            if result.get("success"):
                st.success("Accident record successfully saved!")
                st.write(
                    "Database Record ID:",
                    result["data"][0].get("id", "Saved")
                )
                st.balloons()
            else:
                st.error(
                    "Unable to save the record. Check your login session "
                    "and database permissions."
                )
                st.code(result.get("error", "Unknown database error"))

# =========================================================
# REGISTERED ACCIDENTS
# =========================================================
elif page == "Registered Accidents":
    st.subheader("📋 Registered Accident Records")
    with st.spinner("Loading registered accidents..."):
        registered_data = get_registered_accidents()

    if registered_data:
        registered_df = pd.DataFrame(registered_data)
        st.metric("Total Registered Accidents", f"{len(registered_df):,}")
        search_text = st.text_input("Search by location")
        if search_text.strip() and "location" in registered_df.columns:
            registered_df = registered_df[
                registered_df["location"].astype(str).str.contains(
                    search_text, case=False, na=False
                )
            ]
        if "accident_date" in registered_df.columns:
            registered_df = registered_df.sort_values(
                "accident_date", ascending=False
            )
        st.dataframe(
            registered_df, use_container_width=True, hide_index=True
        )
        st.download_button(
            "Download Records as CSV",
            data=registered_df.to_csv(index=False).encode("utf-8"),
            file_name="RoadGuard_Registered_Accidents.csv",
            mime="text/csv",
        )
    else:
        st.info("No registered accident records found, or the database returned no records.")

# =========================================================
# VALIDATE HISTORICAL DATA FOR DATA-BASED PAGES
# =========================================================
elif page in [
    "Overview Dashboard",
    "Accident Analytics",
    "Hotspot Explorer",
    "Location Prioritization",
    "Accident Prediction",
    "AI Assistant",
    "Reports",
]:
    if accident_data is None or accident_data.empty:
        st.error("Historical dataset not found. Check data/accident_data.csv.")
        st.stop()

# =========================================================
# OVERVIEW DASHBOARD
# =========================================================
if page == "Overview Dashboard":
    st.subheader("📊 Project Overview")
    total_records = len(accident_data)

    deaths_col = find_col(accident_data, ["Died", "Deaths"])
    injured_col = find_col(accident_data, ["Injured"])
    total_deaths = (
        int(numeric_series(accident_data, deaths_col).fillna(0).sum())
        if deaths_col else 0
    )
    total_injured = (
        int(numeric_series(accident_data, injured_col).fillna(0).sum())
        if injured_col else 0
    )
    fatal_records = 0
    if fatal_col:
        fatal_records = int(
            (numeric_series(accident_data, fatal_col) == 1).sum()
        )
    gps_records = len(gps_data) if gps_data is not None else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Accidents", f"{total_records:,}")
    c2.metric("Fatal Records", f"{fatal_records:,}")
    c3.metric("People Injured", f"{total_injured:,}")
    c4.metric("Valid GPS Records", f"{gps_records:,}")

    left, right = st.columns(2)
    with left:
        st.markdown("### Accidents by Year")
        if year_col:
            yearly = accident_data.groupby(year_col).size().reset_index(name="Accidents")
            show_chart(px.bar(
                yearly, x=year_col, y="Accidents", text="Accidents",
                title="Year-wise Accident Distribution"
            ))
        else:
            st.info("Year information is unavailable.")

    with right:
        st.markdown("### Fatal vs Non-Fatal")
        if fatal_col:
            values = numeric_series(accident_data, fatal_col)
            summary = pd.DataFrame({
                "Category": ["Fatal", "Non-Fatal"],
                "Records": [int((values == 1).sum()), int((values == 0).sum())],
            })
            show_chart(px.pie(
                summary, names="Category", values="Records",
                hole=0.45, title="Accident Severity Distribution"
            ))
        else:
            st.info("Fatality information is unavailable.")

    st.divider()
    st.markdown("### Key Project Findings")
    st.write(
        "This dashboard presents historical accident records and supports "
        "evidence-based road safety planning."
    )
    st.caption(
        "Recorded counts and sample proportions are not exposure-adjusted "
        "accident rates. Traffic-volume data is not currently included."
    )

# =========================================================
# ACCIDENT ANALYTICS
# =========================================================
elif page == "Accident Analytics":
    st.subheader("📈 Accident Statistical Analytics")
    results = run_statistical_analysis(accident_data)
    if isinstance(results, dict):
        st.markdown("### Statistical Summary")
        for key, value in results.items():
            if isinstance(value, (int, float, str)):
                st.write(f"**{key.replace('_', ' ').title()}:** {value}")

    st.divider()
    left, right = st.columns(2)
    with left:
        if month_col:
            st.markdown("### Monthly Accident Pattern")
            monthly = monthly_summary(accident_data, month_col)
            show_chart(px.bar(
                monthly, x="Month Name", y="Records", text="Records",
                title="Accidents by Month"
            ))
    with right:
        if cause_col:
            st.markdown("### Leading Accident Causes")
            causes = (
                accident_data[cause_col].fillna("Unknown")
                .value_counts().head(10).reset_index()
            )
            causes.columns = ["Cause", "Records"]
            fig = px.bar(
                causes, x="Records", y="Cause", orientation="h",
                title="Top 10 Accident Causes"
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            show_chart(fig)

    if area_col:
        st.markdown("### Accident Distribution by Area")
        areas = (
            accident_data[area_col].fillna("Unknown")
            .value_counts().head(10).reset_index()
        )
        areas.columns = ["Area", "Records"]
        show_chart(px.bar(areas, x="Area", y="Records", title="Top Accident Areas"))

    st.markdown("### Detailed Statistical Results")
    st.dataframe(
        accident_data.describe(include="all").T,
        use_container_width=True
    )

# =========================================================
# HOTSPOT EXPLORER
# =========================================================
elif page == "Hotspot Explorer":
    st.subheader("📍 Geographic Accident Hotspots")
    if gps_data is None or gps_data.empty:
        st.warning("GPS accident dataset is unavailable.")
    else:
        lat_col = find_col(gps_data, ["latitude", "lat"])
        lon_col = find_col(gps_data, ["longitude", "lon", "lng"])
        if lat_col is None or lon_col is None:
            st.error("Latitude or longitude columns not found.")
        else:
            map_data = gps_data.copy()
            map_data[lat_col] = pd.to_numeric(map_data[lat_col], errors="coerce")
            map_data[lon_col] = pd.to_numeric(map_data[lon_col], errors="coerce")
            map_data = map_data.dropna(subset=[lat_col, lon_col])
            map_data = map_data[
                map_data[lat_col].between(-90, 90)
                & map_data[lon_col].between(-180, 180)
            ]
            if map_data.empty:
                st.warning("No valid GPS coordinates found.")
            else:
                st.metric("Valid GPS Accident Records", f"{len(map_data):,}")
                st.markdown("### Accident Location Map")
                map_data["_Map_Size"] = 1
                map_fatal_col = find_col(map_data, ["Fatal (1/0)", "Fatal"])
                fig = px.scatter_map(
                    map_data,
                    lat=lat_col,
                    lon=lon_col,
                    color=map_fatal_col if map_fatal_col else None,
                    size="_Map_Size",
                    size_max=9,
                    zoom=10,
                    map_style="open-street-map",
                    title="Recorded Accident Locations in Multan",
                )
                show_chart(fig)
                st.caption("Each point represents a recorded accident with valid GPS coordinates.")

                st.divider()
                st.markdown("### Hotspot Detection")
                eps = st.slider(
                    "Clustering distance (km)", 0.1, 2.0, 0.5, 0.1
                )
                min_samples = st.slider(
                    "Minimum accidents per cluster", 2, 15, 3
                )
                if st.button("Detect Geographic Hotspots"):
                    with st.spinner("Detecting hotspots..."):
                        try:
                            hotspots = detect_hotspots(
                                map_data, eps=eps, min_samples=min_samples
                            )
                            if hotspots is not None and not hotspots.empty:
                                st.success(f"{len(hotspots)} hotspot clusters identified.")
                                st.dataframe(hotspots, use_container_width=True)
                            else:
                                st.info(
                                    "No clusters detected. Try changing the "
                                    "distance or minimum record settings."
                                )
                        except Exception as error:
                            st.error(f"Hotspot detection error: {error}")

# =========================================================
# LOCATION PRIORITIZATION
# =========================================================
elif page == "Location Prioritization":
    st.subheader("🎯 Candidate Location Prioritization")
    if candidate_data is None or candidate_data.empty:
        st.warning("Candidate location dataset is unavailable.")
    else:
        st.write(
            "Locations are ranked using historical accident frequency, "
            "fatal records and year coverage."
        )
        try:
            ranked_data = calculate_priority(candidate_data.copy())
            if ranked_data is None or ranked_data.empty:
                st.warning("No priority results available.")
            else:
                st.markdown("### Priority Ranking")
                st.dataframe(ranked_data, use_container_width=True)
                score_col = find_col(ranked_data, ["Priority_Score"])
                rank_col = find_col(ranked_data, ["rank"])
                if score_col:
                    chart_data = ranked_data.copy()
                    label_col = rank_col if rank_col else chart_data.columns[0]
                    chart_data[label_col] = chart_data[label_col].astype(str)
                    fig = px.bar(
                        chart_data.head(15), x=score_col, y=label_col,
                        orientation="h", title="Top 15 Priority Locations",
                        text=score_col
                    )
                    fig.update_layout(yaxis={"categoryorder": "total ascending"})
                    show_chart(fig)
                st.markdown("### How Priority is Calculated")
                st.info(
                    "Priority Score = 50% accident count + 30% fatal "
                    "accident count + 20% year coverage."
                )
                st.caption(
                    "This is a historical planning indicator, not a "
                    "prediction of future accidents."
                )
                with st.expander("Understand the Priority Method"):
                    st.write(explain_priority())
        except Exception as error:
            st.error(f"Priority calculation error: {error}")

# =========================================================
# ACCIDENT PREDICTION
# =========================================================
elif page == "Accident Prediction":
    st.subheader("🧠 Accident Fatal-Outcome Risk Estimation")
    st.write(
        "This research prototype estimates whether a reported accident "
        "may be fatal, using patterns learned from historical records."
    )
    st.warning(
        "Important: This estimates fatal-outcome risk conditional on an "
        "accident already being reported. It does NOT predict whether, "
        "when, or where a future accident will occur. It is not an "
        "emergency decision tool."
    )

    try:
        with st.spinner("Training/loading the Random Forest model..."):
            prediction_model, model_metrics = get_prediction_model(accident_data)

        st.success("Random Forest model is ready.")
        st.markdown("### Model Evaluation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{model_metrics['accuracy']:.1%}")
        m2.metric("Precision", f"{model_metrics['precision']:.1%}")
        m3.metric("Recall", f"{model_metrics['recall']:.1%}")
        m4.metric("F1-score", f"{model_metrics['f1_score']:.1%}")

        st.caption(
            f"Training records: {model_metrics['training_records']:,} | "
            f"Testing records: {model_metrics['testing_records']:,}. "
            "These are results from a stratified random holdout split; "
            "temporal validation is still needed before operational use."
        )

        st.markdown("#### Confusion Matrix")
        cm = model_metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Non-fatal", "Actual: Fatal"],
            columns=["Predicted: Non-fatal", "Predicted: Fatal"],
        )
        st.dataframe(cm_df, use_container_width=True)

        st.divider()
        st.markdown("### Estimate Risk for a Reported Accident")
        st.write("Enter the known details of an accident. Do not guess unknown values.")

        features = [
            "Month",
            "Weekday (1=Mon)",
            "Hour (start)",
            "Area",
            "Cause",
            "Collision type",
            "Vehicles",
        ]
        missing_features = [col for col in features if col not in accident_data.columns]
        if missing_features:
            st.error(f"Prediction dataset is missing required columns: {missing_features}")
        else:
            with st.form("fatality_prediction_form"):
                p1, p2, p3 = st.columns(3)
                with p1:
                    month_value = st.selectbox(
                        "Month", list(range(1, 13)),
                        index=0
                    )
                    weekday_value = st.selectbox(
                        "Weekday (1=Monday)", list(range(1, 8)),
                        index=0
                    )
                    hour_value = st.selectbox(
                        "Hour (0–23)", list(range(24)),
                        index=12
                    )
                with p2:
                    area_options = safe_options(
                        accident_data, "Area", ["Unknown"]
                    )
                    cause_options = safe_options(
                        accident_data, "Cause", ["Unknown"]
                    )
                    area_value = st.selectbox("Area", area_options)
                    cause_value = st.selectbox("Cause", cause_options)
                with p3:
                    collision_options = safe_options(
                        accident_data, "Collision type", ["Unknown"]
                    )
                    collision_value = st.selectbox(
                        "Collision type", collision_options
                    )
                    vehicle_value = st.number_input(
                        "Vehicles involved", min_value=1, max_value=50,
                        value=2, step=1
                    )

                predict_clicked = st.form_submit_button(
                    "Estimate Fatal-Outcome Risk",
                    use_container_width=True
                )

            if predict_clicked:
                input_values = {
                    "Month": int(month_value),
                    "Weekday (1=Mon)": int(weekday_value),
                    "Hour (start)": int(hour_value),
                    "Area": area_value,
                    "Cause": cause_value,
                    "Collision type": collision_value,
                    "Vehicles": int(vehicle_value),
                }
                try:
                    prediction_result = predict_accident_severity(
                        prediction_model, input_values
                    )
                    st.markdown("### Model Result")
                    st.metric(
                        "Estimated Fatal-Outcome Probability",
                        f"{prediction_result['fatal_probability']:.2f}%"
                    )
                    st.write(
                        "**Model classification:**",
                        "Fatal outcome" if prediction_result["prediction"] == 1
                        else "Non-fatal outcome"
                    )
                    st.write(
                        "**Risk category:**",
                        prediction_result["risk_level"]
                    )
                    st.info(prediction_result["interpretation"])
                    st.caption(
                        "This is a statistical estimate based on historical "
                        "records, not a guarantee, causal conclusion, or "
                        "replacement for professional assessment."
                    )
                except Exception as error:
                    st.error(f"Prediction could not be generated: {error}")

    except Exception as error:
        st.error(f"Prediction model could not be trained: {error}")
        st.info(
            "Check that data/accident_data.csv contains both fatal and "
            "non-fatal records and all required prediction columns."
        )

# =========================================================
# AI ASSISTANT
# =========================================================
elif page == "AI Assistant":
    st.subheader("🤖 RoadGuard AI Assistant")
    st.write(
        "Ask questions about historical Multan road accident patterns "
        "and candidate locations."
    )
    st.info(
        "The current assistant uses local, data-grounded question-answering "
        "logic. It does not use an external LLM API."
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
                        question, accident_data, gps_data, candidate_data
                    )
                    st.markdown("### Answer")
                    st.write(response)
                except Exception as error:
                    st.error(f"Assistant error: {error}")

# =========================================================
# REPORTS
# =========================================================
elif page == "Reports":
    st.subheader("📄 Project Reports")
    st.write(
        "Generate a report using the available accident, GPS and "
        "candidate-location datasets."
    )
    if st.button("Generate Project Report"):
        with st.spinner("Generating report..."):
            try:
                report = generate_report(
                    accident_data, gps_data, candidate_data
                )
                if isinstance(report, bytes):
                    st.download_button(
                        "Download Report",
                        data=report,
                        file_name="RoadGuard_AI_Report",
                        mime="application/octet-stream",
                    )
                elif isinstance(report, str):
                    st.download_button(
                        "Download Report",
                        data=report,
                        file_name="RoadGuard_AI_Report.txt",
                        mime="text/plain",
                    )
                else:
                    st.write(report)
            except Exception as error:
                st.error(f"Report generation error: {error}")

# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About":
    st.subheader("ℹ️ About RoadGuard AI")
    st.markdown("""
### Intelligent Road Safety Analytics and Decision-Support System

**RoadGuard AI** is a data-driven road safety analytics prototype
developed for Multan, Pakistan.

### Study Scope
- Study period: 2023–2025
- Historical accident records: 762
- Records with valid GPS coordinates: 743
- Candidate locations identified: 26

### Main Capabilities
1. Historical accident data analysis
2. Interactive statistical charts
3. Geographic accident visualization
4. Hotspot detection using clustering
5. Candidate location prioritization
6. Random Forest fatal-outcome risk estimation
7. Data-grounded AI assistant
8. Project report generation
9. New accident registration and database record management

### Important Limitations
This prototype analyzes historical recorded data. The prediction page
estimates fatal outcome among reported accidents; it does not forecast
future accident occurrence or exact locations. Traffic-volume and
exposure data are not currently included. Model outputs and priority
scores support research and planning, not replace professional decisions.
""")

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.markdown("""
<div style="text-align:center;padding:12px;">
  <b>ROADGUARD AI</b><br>
  <span>Data-Driven Road Safety Decision Support</span><br>
  <span>Multan, Pakistan | 2023–2025</span>
</div>
""", unsafe_allow_html=True)
