"""
=========================================================
Egg Quality Assessment System
Dataset Inspection Tool
=========================================================
"""

from pathlib import Path
from PIL import Image


# =====================================================
# PATH
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"


# =====================================================
# SUPPORTED IMAGE TYPES
# =====================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# =====================================================
# INSPECT DATASET
# =====================================================

def inspect_dataset():

    print("=" * 60)
    print("EGG DATASET INSPECTION")
    print("=" * 60)

    if not RAW_DIR.exists():

        print(
            f"ERROR: Dataset folder does not exist:\n"
            f"{RAW_DIR}"
        )

        return

    images = [
        file
        for file in RAW_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:

        print("No image files found.")

        return

    print(
        f"\nFound {len(images)} image(s).\n"
    )

    valid_images = 0
    invalid_images = 0

    for index, image_path in enumerate(
        sorted(images),
        start=1
    ):

        try:

            with Image.open(image_path) as image:

                width, height = image.size

                print(
                    f"{index:02d}. "
                    f"{image_path.name}"
                )

                print(
                    f"    Format : {image.format}"
                )

                print(
                    f"    Size   : "
                    f"{width} x {height}"
                )

                print(
                    f"    Mode   : {image.mode}"
                )

                print()

                valid_images += 1

        except Exception as error:

            print(
                f"{index:02d}. "
                f"{image_path.name}"
            )

            print(
                f"    ERROR: {error}"
            )

            print()

            invalid_images += 1

    print("=" * 60)

    print(
        f"Valid images  : {valid_images}"
    )

    print(
        f"Invalid images: {invalid_images}"
    )

    print(
        f"Total images  : {len(images)}"
    )

    print("=" * 60)


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    inspect_dataset()