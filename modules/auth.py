import streamlit as st
from modules.database import get_supabase_client

def officer_login():
    st.subheader("Traffic Police Officer Login")

    # Widget key aur session key ALAG rakha hai, yehi asal bug tha
    email = st.text_input("Officer Email", key="login_email_input")
    password = st.text_input(
        "Password",
        type="password",
        key="login_password_input"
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

            # Agar session None hai to login adhoora hai
            if not response.session:
                st.error("Login failed. Please confirm your email in Supabase.")
                return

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
    if st.button("Logout", key="officer_logout_button"):
        for key in [
            "officer_logged_in",
            "officer_email",
            "supabase_access_token",
            "supabase_refresh_token",
        ]:
            st.session_state.pop(key, None)
        st.rerun()
