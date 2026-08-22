"""
=========================================================
PDF Report Generator
=========================================================
"""

from pathlib import Path
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet


def generate_pdf(data, output_file):

    styles = getSampleStyleSheet()

    doc = SimpleDocTemplate(output_file)

    elements = []

    elements.append(
        Paragraph(
            "Egg Quality Assessment Report",
            styles["Heading1"]
        )
    )

    table_data = [[
        "User",
        "Image",
        "Prediction",
        "Confidence",
        "Date"
    ]]

    for row in data:

        table_data.append([

            row["username"],

            row["image_name"],

            row["prediction"],

            f"{row['confidence']:.2f}%",

            row["created_at"]

        ])

    table = Table(table_data)

    table.setStyle(

        TableStyle([

            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("GRID", (0, 0), (-1, -1), 1, colors.black),

            ("BACKGROUND", (0, 1), (-1, -1), colors.beige)

        ])

    )

    elements.append(table)

    doc.build(elements)

    return output_file