
import streamlit as st
from supabase import create_client, Client


@st.cache_resource
def get_supabase_client() -> Client:
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]

    return create_client(url, key)


def register_accident(accident_data):
    try:
        supabase = get_supabase_client()

        response = (
            supabase.table("accident_registry")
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
        supabase = get_supabase_client()

        response = (
            supabase.table("accident_registry")
            .select("*")
            .order("accident_date", desc=True)
            .execute()
        )

        return response.data

    except Exception as error:
        st.error(f"Database error: {error}")
        return []
