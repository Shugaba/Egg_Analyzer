"""
=========================================================
Egg Quality Assessment System
Main Application
=========================================================
"""

import streamlit as st

from utils.authentication import authenticate
from ui.dashboard import show_dashboard
from ui.analyze import show_analyze_page
from ui.history import show_history_page
from ui.reports import show_reports_page
from ui.performance import show_performance_page
from utils.style import load_css

# ------------------------------------------------------
# Page Configuration
# ------------------------------------------------------

st.set_page_config(
    page_title="Egg Quality Assessment System",
    page_icon="🥚",
    layout="wide"
)
load_css()
# ------------------------------------------------------
# Session State
# ------------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user" not in st.session_state:
    st.session_state.user = None

# ------------------------------------------------------
# Login Page
# ------------------------------------------------------

def login_page():

    st.title("🥚 Egg Quality Assessment System")

    st.subheader("User Login")

    username = st.text_input("Username")

    password = st.text_input(
        "Password",
        type="password"
    )

    if st.button("Login"):

        user = authenticate(
            username,
            password
        )

        if user:

            st.session_state.logged_in = True
            st.session_state.user = dict(user)

            st.success("Login Successful")

            st.rerun()

        else:

            st.error("Invalid Username or Password")


# ------------------------------------------------------
# Sidebar
# ------------------------------------------------------

def sidebar():

    st.sidebar.title("🥚 Navigation")

    st.sidebar.write(
        f"Welcome, **{st.session_state.user['username']}**"
    )

    menu = st.sidebar.radio(

        "Select Page",

        [

            "Dashboard",

            "Analyze Egg",

            "History",

            "Reports",

            "Performance",

            "Settings",

            "About",

            "Logout"

        ]

    )

    st.sidebar.markdown("---")

    st.sidebar.caption("Egg Quality Assessment System v1.0")

    return menu


# ------------------------------------------------------
# Main Application
# ------------------------------------------------------

if st.session_state.logged_in:

    page = sidebar()

    # ------------------------------------
    # Dashboard
    # ------------------------------------

    if page == "Dashboard":

        show_dashboard(
            st.session_state.user
        )

    # ------------------------------------
    # Analyze Egg
    # ------------------------------------

    elif page == "Analyze Egg":

        show_analyze_page(
            st.session_state.user
        )

    # ------------------------------------
    # History
    # ------------------------------------

    elif page == "History":

        show_history_page(
            st.session_state.user
        )

    # ------------------------------------
    # Reports
    # ------------------------------------

    elif page == "Reports":

        show_reports_page(
            st.session_state.user
        )

    # ------------------------------------
    # Performance
    # ------------------------------------

    elif page == "Performance":

        show_performance_page(
            st.session_state.user
        )
    # ------------------------------------
    # Settings
    # ------------------------------------

    elif page == "Settings":

        st.title("⚙️ Settings")

        st.info(
            """
            Settings module coming soon.

            Future options:

            • Change Password

            • Manage Users

            • Backup Database

            • Restore Database

            • Theme Configuration

            • AI Model Configuration
            """
        )

    # ------------------------------------
    # About
    # ------------------------------------

    elif page == "About":

        st.title("ℹ️ About")

        st.markdown("""
# 🥚 Egg Quality Assessment System

### Version 1.0

The Egg Quality Assessment System is an Artificial Intelligence powered application developed for automatic egg quality assessment using candled egg images.

---

## Features

- 🔐 User Authentication
- 📷 Egg Image Upload
- 🤖 AI Egg Detection
- 🥚 Egg Classification
- 🗄 SQLite Database
- 📜 Prediction History
- 📄 PDF Report Generation
- 📊 Dashboard Statistics
- 📈 Performance Monitoring
- 📁 Export Reports
- ⚙ System Settings

---

## Artificial Intelligence

The application uses two AI models:

### Egg Detector

Detects whether an egg exists in the uploaded image.

### Egg Classifier

Classifies eggs into:

- Fertile
- Infertile
- Dead-in-Shell

(Currently placeholder models are being used until the trained MobileNetV2 models are integrated.)

---

## Developed For

Final Year Project

Bachelor of Computer Science

Nigerian Army University Biu
""")

    # ------------------------------------
    # Logout
    # ------------------------------------

    elif page == "Logout":

        st.session_state.logged_in = False
        st.session_state.user = None

        st.success("Logged out successfully.")

        st.rerun()

# ------------------------------------------------------
# Login Screen
# ------------------------------------------------------

else:

    login_page()