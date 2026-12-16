import streamlit as st
from supabase import create_client

def get_supabase_client():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)

def get_authenticated_client():
    access_token = st.session_state.get("supabase_access_token")
    refresh_token = st.session_state.get("supabase_refresh_token")

    if not access_token:
        raise Exception(
            "Access token missing. Please logout and login again."
        )

    if not refresh_token:
        raise Exception(
            "Refresh token missing. Please logout and login again."
        )

    supabase = get_supabase_client()

    try:
        response = supabase.auth.set_session(
            access_token,
            refresh_token
        )

        session = getattr(response, "session", None)

        if session:
            st.session_state["supabase_access_token"] = (
                session.access_token
            )
            st.session_state["supabase_refresh_token"] = (
                session.refresh_token
            )

        return supabase

    except Exception as error:
        raise Exception(
            f"Supabase authentication error: {error}"
        )

def register_accident(accident_data):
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
    try:
        supabase = get_authenticated_client()

        response = (
            supabase
            .table("accident_registry")
            .select("*")
            .order("accident_date", desc=True)
            .execute()
        )

        return response.data or []

    except Exception as error:
        # Error ko chhupana nahi, wapas bhejna hai taake app.py dikha sake
        return {
            "success": False,
            "error": str(error)
        }
