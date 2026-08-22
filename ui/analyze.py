"""
=========================================================
Egg Quality Assessment System
Analyze Egg Page
=========================================================
"""

from pathlib import Path
from datetime import datetime

import streamlit as st

from database.database import Database
from utils.preprocessing import ImagePreprocessor
from utils.predictor import EggPredictor

# -----------------------------------------------------
# Initialize
# -----------------------------------------------------

db = Database()

predictor = EggPredictor()

UPLOAD_DIR = Path("assets/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------
# Analyze Page
# -----------------------------------------------------

def show_analyze_page(user):

    st.title("🥚 Egg Quality Analysis")

    st.write(
        """
        Upload a candled egg image to allow the AI system to analyze it.
        """
    )

    st.info(
        """
        **Supported image formats**

        • JPG

        • JPEG

        • PNG
        """
    )

    uploaded = st.file_uploader(
        "Choose Egg Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is None:
        return

    # -----------------------------------------
    # Load Image
    # -----------------------------------------

    image = ImagePreprocessor.load_image(uploaded)

    st.image(
        image,
        caption="Uploaded Egg Image",
        use_container_width=True
    )

    st.write("---")

    if st.button(
        "🔍 Analyze Egg",
        use_container_width=True,
        type="primary"
    ):

        with st.spinner("Analyzing image... Please wait..."):

            result = predictor.predict(image)

        if not result["success"]:

            st.error(result["message"])

            return

        # -----------------------------------------
        # Save Image
        # -----------------------------------------

        filename = (
            datetime.now().strftime("%Y%m%d_%H%M%S_")
            + uploaded.name
        )

        save_path = UPLOAD_DIR / filename

        image.save(save_path)

        # -----------------------------------------
        # Save Prediction
        # -----------------------------------------

        db.save_prediction(

            user_id=user["id"],

            image_name=uploaded.name,

            prediction=result["prediction"],

            confidence=result["confidence"],

            detector_confidence=result["detector_confidence"],

            image_path=str(save_path)

        )

        # -----------------------------------------
        # Results
        # -----------------------------------------

        st.success("✅ Analysis completed successfully!")

        st.subheader("📋 Analysis Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "🥚 Prediction",
                result["prediction"]
            )

            st.metric(
                "🎯 Classification Confidence",
                f"{result['confidence']:.2f}%"
            )

        with col2:

            st.metric(
                "🔍 Egg Detection",
                f"{result['detector_confidence']:.2f}%"
            )

            st.metric(
                "👤 Analyzed By",
                user["username"]
            )

        st.write("---")

        st.subheader("📄 Image Information")

        info1, info2 = st.columns(2)

        with info1:

            st.write(f"**Image Name:** {uploaded.name}")

            st.write(f"**Saved File:** {filename}")

        with info2:

            st.write(
                f"**Analysis Date:** {datetime.now().strftime('%d-%m-%Y')}"
            )

            st.write(
                f"**Analysis Time:** {datetime.now().strftime('%H:%M:%S')}"
            )

        st.success(
            "The analysis has been saved successfully to the database."
        )

        st.info(
            """
            **Current Status**

            The application is currently using placeholder AI models.

            After training the MobileNetV2 models, this page will automatically display:

            • Fertile Egg

            • Infertile Egg

            • Dead-in-Shell

            together with the real AI confidence scores.
            """
        )