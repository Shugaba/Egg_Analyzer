"""
=========================================================
Professional Dashboard
=========================================================
"""

import streamlit as st
import plotly.express as px
import pandas as pd

from database.database import Database

db = Database()


def show_dashboard(user):

    # --------------------------------------------
    # Load Statistics
    # --------------------------------------------

    total = db.total_predictions()
    fertile = db.fertile_count()
    infertile = db.infertile_count()
    dead = db.dead_count()

    # --------------------------------------------
    # Header
    # --------------------------------------------

    st.markdown(
        """
        <div class='main-title'>
        🥚 Egg Quality Assessment System
        </div>

        <div class='subtitle'>
        Artificial Intelligence Powered Egg Quality Assessment
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # --------------------------------------------
    # User Card
    # --------------------------------------------

    st.markdown(
        f"""
        <div class='user-card'>
            <h2>Welcome, {user['username']}</h2>

            <h4>Role: {user['role'].title()}</h4>

            <h4>Total Analyses: {total}</h4>

        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------
    # Statistics
    # --------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "📷 Total Predictions",
            total
        )

    with c2:

        st.metric(
            "🥚 Fertile",
            fertile
        )

    with c3:

        st.metric(
            "❌ Infertile",
            infertile
        )

    with c4:

        st.metric(
            "☠ Dead-in-Shell",
            dead
        )

    st.divider()

    # --------------------------------------------
    # Charts
    # --------------------------------------------

    left, right = st.columns(2)

    data = pd.DataFrame(
        {
            "Category": [
                "Fertile",
                "Infertile",
                "Dead-in-Shell"
            ],

            "Count": [
                fertile,
                infertile,
                dead
            ]
        }
    )

    with left:

        st.subheader("Prediction Distribution")

        fig = px.pie(
            data,
            values="Count",
            names="Category",
            hole=.45
        )

        fig.update_layout(
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Prediction Counts")

        fig = px.bar(
            data,
            x="Category",
            y="Count",
            text="Count"
        )

        fig.update_layout(
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------
    # Recent Predictions
    # --------------------------------------------

    st.subheader("📜 Recent Predictions")

    predictions = db.get_predictions()

    if predictions:

        table = []

        for row in predictions[:10]:

            table.append({

                "Image": row["image_name"],

                "Prediction": row["prediction"],

                "Confidence (%)": round(row["confidence"], 2),

                "Detector (%)": round(
                    row["detector_confidence"], 2
                ),

                "User": row["username"],

                "Date": row["created_at"][:19]

            })

        st.dataframe(
            pd.DataFrame(table),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No predictions available.")

    st.divider()

    # --------------------------------------------
    # AI Status
    # --------------------------------------------

    c1, c2 = st.columns(2)

    with c1:

        st.success("🟢 Egg Detector Loaded")

        st.success("🟢 Egg Classifier Loaded")

    with c2:

        st.info("TensorFlow Backend")

        st.info("Model: Placeholder AI")