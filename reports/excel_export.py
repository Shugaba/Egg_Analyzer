"""
Excel Export
"""

import pandas as pd


def export_excel(data, filename):

    records = []

    for row in data:

        records.append({

            "User": row["username"],

            "Image": row["image_name"],

            "Prediction": row["prediction"],

            "Confidence": row["confidence"],

            "Detector": row["detector_confidence"],

            "Date": row["created_at"]

        })

    df = pd.DataFrame(records)

    df.to_excel(
        filename,
        index=False
    )

    return filename