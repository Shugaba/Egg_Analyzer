"""
=========================================================
Egg Quality Assessment System
Dataset Preparation Tool
=========================================================

This tool helps organize egg images into the correct
training classes before MobileNetV2 training.

Classes:
    - Fertile
    - Infertile
    - Dead-in-Shell
    - Unknown / Skip
=========================================================
"""

from pathlib import Path
import shutil

from PIL import Image


# =====================================================
# PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_DIR / "assets" / "uploads"

DATASET_DIR = PROJECT_DIR / "dataset"

FERTILE_DIR = DATASET_DIR / "fertile"

INFERTILE_DIR = DATASET_DIR / "infertile"

DEAD_DIR = DATASET_DIR / "dead_in_shell"

UNKNOWN_DIR = DATASET_DIR / "unknown"


# =====================================================
# SUPPORTED IMAGE FORMATS
# =====================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# =====================================================
# CREATE DIRECTORIES
# =====================================================

def create_directories():

    FERTILE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    INFERTILE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DEAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    UNKNOWN_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# =====================================================
# FIND SOURCE IMAGES
# =====================================================

def find_images():

    if not SOURCE_DIR.exists():

        print(
            f"\nERROR: Source directory does not exist:\n"
            f"{SOURCE_DIR}"
        )

        return []

    images = []

    for file in SOURCE_DIR.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(file)

    return sorted(images)


# =====================================================
# CHECK IMAGE
# =====================================================

def check_image(image_path):

    try:

        with Image.open(image_path) as image:

            image.verify()

        return True

    except Exception:

        return False


# =====================================================
# DISPLAY IMAGE INFORMATION
# =====================================================

def image_information(image_path):

    try:

        with Image.open(image_path) as image:

            width, height = image.size

            image_format = image.format

            return (
                image_format,
                width,
                height
            )

    except Exception:

        return (
            "Unknown",
            0,
            0
        )


# =====================================================
# COPY IMAGE
# =====================================================

def copy_image(
    source,
    destination_dir
):

    destination = destination_dir / source.name

    # Prevent accidental overwrite
    if destination.exists():

        stem = source.stem
        suffix = source.suffix

        counter = 1

        while destination.exists():

            destination = (
                destination_dir
                / f"{stem}_{counter}{suffix}"
            )

            counter += 1

    shutil.copy2(
        source,
        destination
    )

    return destination


# =====================================================
# DATASET SUMMARY
# =====================================================

def count_images(directory):

    if not directory.exists():
        return 0

    return sum(
        1
        for file in directory.iterdir()
        if file.is_file()
        and file.suffix.lower()
        in IMAGE_EXTENSIONS
    )


def show_summary():

    fertile = count_images(
        FERTILE_DIR
    )

    infertile = count_images(
        INFERTILE_DIR
    )

    dead = count_images(
        DEAD_DIR
    )

    unknown = count_images(
        UNKNOWN_DIR
    )

    total = (
        fertile
        + infertile
        + dead
        + unknown
    )

    print()
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(
        f"Fertile        : {fertile}"
    )

    print(
        f"Infertile      : {infertile}"
    )

    print(
        f"Dead-in-Shell  : {dead}"
    )

    print(
        f"Unknown        : {unknown}"
    )

    print(
        f"Total          : {total}"
    )

    print("=" * 60)


# =====================================================
# MAIN DATASET PREPARATION
# =====================================================

def prepare_dataset():

    print()
    print("=" * 60)
    print("EGG DATASET PREPARATION")
    print("=" * 60)

    create_directories()

    images = find_images()

    if not images:

        print()
        print(
            "No images were found in:"
        )

        print(
            SOURCE_DIR
        )

        return

    print()
    print(
        f"Found {len(images)} image(s)."
    )

    print()
    print(
        "For each image select its correct class."
    )

    print()
    print("Options:")
    print("  1 = Fertile")
    print("  2 = Infertile")
    print("  3 = Dead-in-Shell")
    print("  4 = Unknown / Skip")
    print("  q = Quit")
    print()

    processed = 0

    for index, image_path in enumerate(
        images,
        start=1
    ):

        print()
        print("-" * 60)

        print(
            f"Image {index}/{len(images)}"
        )

        print(
            f"Name: {image_path.name}"
        )

        if not check_image(image_path):

            print(
                "WARNING: Invalid image. "
                "Skipping."
            )

            continue

        image_format, width, height = (
            image_information(image_path)
        )

        print(
            f"Format: {image_format}"
        )

        print(
            f"Size: {width} x {height}"
        )

        print()
        print(
            "IMPORTANT: "
            "Only select a class if you know "
            "the actual biological label."
        )

        while True:

            choice = input(
                "\nClass [1/2/3/4/q]: "
            ).strip().lower()

            if choice == "q":

                print()
                print(
                    "Dataset preparation stopped."
                )

                show_summary()

                return

            if choice == "1":

                destination = FERTILE_DIR

                label = "Fertile"

                break

            if choice == "2":

                destination = INFERTILE_DIR

                label = "Infertile"

                break

            if choice == "3":

                destination = DEAD_DIR

                label = "Dead-in-Shell"

                break

            if choice == "4":

                destination = UNKNOWN_DIR

                label = "Unknown"

                break

            print(
                "Invalid option. "
                "Please select 1, 2, 3, 4 or q."
            )

        copied_to = copy_image(
            image_path,
            destination
        )

        processed += 1

        print(
            f"Added as {label}:"
        )

        print(
            f"  {copied_to.relative_to(PROJECT_DIR)}"
        )

    print()
    print("=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)

    print(
        f"Images processed: {processed}"
    )

    show_summary()


# =====================================================
# PROGRAM ENTRY
# =====================================================

if __name__ == "__main__":

    prepare_dataset()