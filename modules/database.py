
import streamlit as st
from supabase import create_client


def get_supabase_client():
    """Create a fresh Supabase client."""
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]

    return create_client(url, key)


def get_authenticated_client():
    """Create a client authenticated as the logged-in officer."""
    access_token = st.session_state.get("supabase_access_token")
    refresh_token = st.session_state.get("supabase_refresh_token")

    if not access_token or not refresh_token:
        raise Exception("Please log in first.")

    supabase = get_supabase_client()

    supabase.auth.set_session(
        access_token,
        refresh_token
    )

    return supabase


def register_accident(accident_data):
    """Save a new accident using the officer's authenticated session."""
    try:
        supabase = get_authenticated_client()

        response = (
            supabase
            .table("accident_registry")
            .insert(accident_data)
            .execute()
        )

        return {
            "success": True,
            "data": response.data
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }


def get_registered_accidents():
    """Retrieve accident records for authenticated officers."""
    try:
        supabase = get_authenticated_client()

        response = (
            supabase
            .table("accident_registry")
            .select("*")
            .order("accident_date", desc=True)
            .execute()
        )

        return response.data

    except Exception as error:
        st.error(f"Database error: {error}")
        return []

