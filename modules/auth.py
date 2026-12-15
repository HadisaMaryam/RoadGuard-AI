
import streamlit as st
from modules.database import get_supabase_client


def officer_login():
    st.subheader("Traffic Police Officer Login")

    email = st.text_input("Officer Email", key="officer_email")
    password = st.text_input(
        "Password",
        type="password",
        key="officer_password"
    )

    if st.button("Login", key="officer_login_button"):
        if not email or not password:
            st.warning("Please enter email and password.")
            return

        try:
            supabase = get_supabase_client()
            response = supabase.auth.sign_in_with_password({
                "email": email,
                "password": password
            })

            st.session_state["officer_logged_in"] = True
            st.session_state["officer_email"] = email
            st.session_state["supabase_access_token"] = (
                response.session.access_token
            )
            st.session_state["supabase_refresh_token"] = (
                response.session.refresh_token
            )

            st.success("Login successful!")
            st.rerun()

        except Exception:
            st.error("Login failed. Check your email and password.")


def officer_logout():
    if st.button("Logout"):
        st.session_state["officer_logged_in"] = False
        st.session_state.pop("supabase_access_token", None)
        st.session_state.pop("supabase_refresh_token", None)
        st.rerun()

