
import streamlit as st
from modules.database import get_supabase_client

st.title("RoadGuard AI — Database Connection Test")

try:
    supabase = get_supabase_client()
    response = supabase.table("accident_registry").select("id").limit(1).execute()

    st.success("Supabase connection successful!")
    st.write("Database is reachable.")
    st.write("Records found:", len(response.data))

except Exception as e:
    st.error("Database connection failed.")
    st.code(str(e))
