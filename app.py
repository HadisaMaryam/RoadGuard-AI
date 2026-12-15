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
