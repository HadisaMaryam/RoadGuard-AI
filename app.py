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
