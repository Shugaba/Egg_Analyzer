"""
=========================================================
Egg Quality Assessment System
AI Model Performance
=========================================================
"""

from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# =====================================================
# PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

METRICS_FILE = MODEL_DIR / "metrics.json"

HISTORY_FILE = MODEL_DIR / "training_history.json"


# =====================================================
# LOAD METRICS
# =====================================================

def load_metrics():

    if not METRICS_FILE.exists():

        return None

    try:

        with open(
            METRICS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except Exception:

        return None


# =====================================================
# LOAD TRAINING HISTORY
# =====================================================

def load_training_history():

    if not HISTORY_FILE.exists():

        return None

    try:

        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except Exception:

        return None


# =====================================================
# METRIC CARD
# =====================================================

def metric_card(
    title,
    value,
    description=""
):

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-title">
                {title}
            </div>

            <div class="metric-value">
                {value}
            </div>

            <div style="
                color:#777;
                font-size:14px;
                margin-top:5px;
            ">
                {description}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# PERFORMANCE PAGE
# =====================================================

def show_performance_page(user):

    st.title(
        "📊 AI Model Performance"
    )

    st.caption(
        "Evaluation and monitoring of the Egg Quality "
        "Classification Model."
    )

    st.divider()

    # -------------------------------------------------
    # Load model information
    # -------------------------------------------------

    metrics = load_metrics()

    history = load_training_history()

    # -------------------------------------------------
    # Model Status
    # -------------------------------------------------

    if metrics is None:

        st.warning(
            "⚠️ The AI model has not been trained yet."
        )

        st.info(
            """
            The Performance page is ready, but actual
            performance metrics will appear after the
            MobileNetV2 egg classification model has
            been trained and evaluated.

            The system will automatically display:

            • Accuracy
            • Precision
            • Recall
            • F1 Score
            • Confusion Matrix
            • Training Accuracy
            • Validation Accuracy
            • Training Loss
            • Validation Loss
            """
        )

        st.divider()

        st.subheader(
            "🤖 Model Configuration"
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            st.metric(
                "Architecture",
                "MobileNetV2"
            )

        with c2:

            st.metric(
                "Classification",
                "3 Classes"
            )

        with c3:

            st.metric(
                "Input Size",
                "224 × 224"
            )

        st.divider()

        st.subheader(
            "🥚 Classification Classes"
        )

        classes = [
            "Fertile",
            "Infertile",
            "Dead-in-Shell"
        ]

        for index, class_name in enumerate(classes, 1):

            st.write(
                f"**{index}.** {class_name}"
            )

        return

    # =================================================
    # REAL METRICS
    # =================================================

    st.success(
        "🟢 Trained AI model loaded successfully."
    )

    # -------------------------------------------------
    # Main Metrics
    # -------------------------------------------------

    accuracy = metrics.get(
        "accuracy",
        0
    )

    precision = metrics.get(
        "precision",
        0
    )

    recall = metrics.get(
        "recall",
        0
    )

    f1 = metrics.get(
        "f1_score",
        0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        metric_card(
            "🎯 Accuracy",
            f"{accuracy:.2f}%",
            "Overall classification accuracy"
        )

    with c2:

        metric_card(
            "🎯 Precision",
            f"{precision:.2f}%",
            "Classification precision"
        )

    with c3:

        metric_card(
            "🔄 Recall",
            f"{recall:.2f}%",
            "Classification sensitivity"
        )

    with c4:

        metric_card(
            "⭐ F1 Score",
            f"{f1:.2f}%",
            "Balanced classification score"
        )

    st.divider()

    # -------------------------------------------------
    # Additional Information
    # -------------------------------------------------

    st.subheader(
        "🤖 Model Information"
    )

    model_name = metrics.get(
        "model_name",
        "MobileNetV2"
    )

    classes = metrics.get(
        "classes",
        [
            "Fertile",
            "Infertile",
            "Dead-in-Shell"
        ]
    )

    test_samples = metrics.get(
        "test_samples",
        0
    )

    training_epochs = metrics.get(
        "epochs",
        0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Model",
            model_name
        )

    with c2:

        st.metric(
            "Classes",
            len(classes)
        )

    with c3:

        st.metric(
            "Test Samples",
            test_samples
        )

    with c4:

        st.metric(
            "Epochs",
            training_epochs
        )

    st.divider()

    # =================================================
    # TRAINING HISTORY
    # =================================================

    if history:

        st.subheader(
            "📈 Training History"
        )

        epochs = history.get(
            "epochs",
            []
        )

        train_accuracy = history.get(
            "accuracy",
            []
        )

        validation_accuracy = history.get(
            "val_accuracy",
            []
        )

        train_loss = history.get(
            "loss",
            []
        )

        validation_loss = history.get(
            "val_loss",
            []
        )

        if epochs and train_accuracy:

            accuracy_data = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Training Accuracy": train_accuracy,
                    "Validation Accuracy":
                        validation_accuracy
                }
            )

            fig = px.line(
                accuracy_data,
                x="Epoch",
                y=[
                    "Training Accuracy",
                    "Validation Accuracy"
                ],
                markers=True,
                title="Training vs Validation Accuracy"
            )

            fig.update_layout(
                height=450,
                yaxis_title="Accuracy",
                xaxis_title="Epoch"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        if epochs and train_loss:

            loss_data = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Training Loss": train_loss,
                    "Validation Loss":
                        validation_loss
                }
            )

            fig = px.line(
                loss_data,
                x="Epoch",
                y=[
                    "Training Loss",
                    "Validation Loss"
                ],
                markers=True,
                title="Training vs Validation Loss"
            )

            fig.update_layout(
                height=450,
                yaxis_title="Loss",
                xaxis_title="Epoch"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # =================================================
    # CONFUSION MATRIX
    # =================================================

    confusion_matrix = metrics.get(
        "confusion_matrix"
    )

    if confusion_matrix:

        st.subheader(
            "🧩 Confusion Matrix"
        )

        class_names = metrics.get(
            "classes",
            [
                "Fertile",
                "Infertile",
                "Dead-in-Shell"
            ]
        )

        matrix_df = pd.DataFrame(
            confusion_matrix,
            index=class_names,
            columns=class_names
        )

        fig = px.imshow(
            matrix_df,
            text_auto=True,
            labels={
                "x": "Predicted",
                "y": "Actual",
                "color": "Samples"
            },
            title="Classification Confusion Matrix"
        )

        fig.update_layout(
            height=500
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =================================================
    # CLASS PERFORMANCE
    # =================================================

    class_metrics = metrics.get(
        "class_metrics"
    )

    if class_metrics:

        st.subheader(
            "🥚 Class Performance"
        )

        class_data = []

        for class_name, values in class_metrics.items():

            class_data.append(
                {
                    "Class": class_name,
                    "Precision":
                        values.get(
                            "precision",
                            0
                        ),
                    "Recall":
                        values.get(
                            "recall",
                            0
                        ),
                    "F1 Score":
                        values.get(
                            "f1_score",
                            0
                        )
                }
            )

        class_df = pd.DataFrame(
            class_data
        )

        st.dataframe(
            class_df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            class_df,
            x="Class",
            y=[
                "Precision",
                "Recall",
                "F1 Score"
            ],
            barmode="group",
            title="Performance by Egg Class"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =================================================
    # FOOTER
    # =================================================

    st.divider()

    st.caption(
        "Egg Quality Assessment System • "
        "AI Model Performance"
    )