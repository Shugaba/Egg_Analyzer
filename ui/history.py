"""
=========================================================
Prediction History
=========================================================
"""

from pathlib import Path
import streamlit as st

from database.database import Database

db = Database()


def show_history_page(user):

    st.title("📜 Prediction History")

    predictions = db.get_predictions()

    if not predictions:
        st.info("No prediction history found.")
        return

    search = st.text_input(
        "🔍 Search by image name"
    )

    filter_prediction = st.selectbox(
        "Filter",
        [
            "All",
            "Unknown",
            "Fertile",
            "Infertile",
            "Dead-in-Shell"
        ]
    )

    st.divider()

    for row in predictions:

        if search:
            if search.lower() not in row["image_name"].lower():
                continue

        if filter_prediction != "All":
            if row["prediction"] != filter_prediction:
                continue

        col1, col2 = st.columns([1, 3])

        with col1:

            image_path = row["image_path"]

            if image_path and Path(image_path).exists():

                st.image(
                    image_path,
                    use_container_width=True
                )

            else:

                st.image(
                    "assets/no_image.png",
                    use_container_width=True
                )

        with col2:

            st.subheader(row["image_name"])

            st.write(f"👤 User: {row['username']}")

            st.write(f"🥚 Prediction: **{row['prediction']}**")

            st.write(
                f"🎯 Confidence: {row['confidence']:.2f}%"
            )

            st.write(
                f"🔍 Detector: {row['detector_confidence']:.2f}%"
            )

            st.write(
                f"📅 {row['created_at']}"
            )

            if st.button(
                f"Delete #{row['id']}",
                key=f"delete_{row['id']}"
            ):

                db.delete_prediction(row["id"])

                st.success("Prediction deleted.")

                st.rerun()

        st.divider()