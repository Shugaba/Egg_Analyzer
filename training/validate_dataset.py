"""
=========================================================
Egg Quality Assessment System
Dataset Validation Tool
=========================================================

Validates the prepared egg dataset before AI training.

Classes:
    - Fertile
    - Infertile
    - Dead-in-Shell
    - Unknown

The script checks:
    - Dataset folders
    - Image validity
    - Image dimensions
    - Supported formats
    - Class distribution
    - Duplicate filenames
    - Minimum training requirements
=========================================================
"""

from pathlib import Path
from collections import Counter
from PIL import Image


# =====================================================
# PROJECT PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"


CLASS_DIRECTORIES = {
    "Fertile": DATASET_DIR / "fertile",
    "Infertile": DATASET_DIR / "infertile",
    "Dead-in-Shell": DATASET_DIR / "dead_in_shell",
    "Unknown": DATASET_DIR / "unknown",
}


# =====================================================
# SUPPORTED IMAGE FORMATS
# =====================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# =====================================================
# RECOMMENDED MINIMUM
# =====================================================

MIN_IMAGES_PER_CLASS = 10


# =====================================================
# FIND IMAGES
# =====================================================

def find_images(directory):

    if not directory.exists():
        return []

    return sorted(
        [
            file
            for file in directory.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


# =====================================================
# VALIDATE IMAGE
# =====================================================

def validate_image(image_path):

    try:

        with Image.open(image_path) as image:

            image.verify()

        return True, ""

    except Exception as error:

        return False, str(error)


# =====================================================
# GET IMAGE INFORMATION
# =====================================================

def get_image_info(image_path):

    try:

        with Image.open(image_path) as image:

            return (
                image.format,
                image.size,
                image.mode
            )

    except Exception:

        return (
            "Unknown",
            (0, 0),
            "Unknown"
        )


# =====================================================
# MAIN VALIDATION
# =====================================================

def validate_dataset():

    print()
    print("=" * 70)
    print("EGG DATASET VALIDATION")
    print("=" * 70)

    print()
    print(
        f"Dataset location:\n{DATASET_DIR}"
    )

    if not DATASET_DIR.exists():

        print()
        print("ERROR: Dataset directory does not exist.")
        print()
        print(
            "Create the dataset first using:"
        )

        print(
            "python training/prepare_dataset.py"
        )

        return

    # -------------------------------------------------
    # Dataset counters
    # -------------------------------------------------

    class_counts = Counter()

    total_images = 0
    valid_images = 0
    invalid_images = 0

    all_filenames = []

    duplicate_names = []

    # -------------------------------------------------
    # Validate each class
    # -------------------------------------------------

    for class_name, directory in CLASS_DIRECTORIES.items():

        print()
        print("-" * 70)
        print(f"{class_name}")
        print("-" * 70)

        if not directory.exists():

            print(
                "Directory: MISSING"
            )

            class_counts[class_name] = 0

            continue

        images = find_images(directory)

        class_counts[class_name] = len(images)

        print(
            f"Directory: {directory}"
        )

        print(
            f"Images: {len(images)}"
        )

        if not images:

            print(
                "WARNING: No images found."
            )

            continue

        for image_path in images:

            total_images += 1

            filename_lower = image_path.name.lower()

            if filename_lower in all_filenames:

                duplicate_names.append(
                    image_path.name
                )

            all_filenames.append(
                filename_lower
            )

            valid, error = validate_image(
                image_path
            )

            if valid:

                valid_images += 1

                image_format, size, mode = (
                    get_image_info(image_path)
                )

                width, height = size

                print(
                    f"  ✓ {image_path.name}"
                )

                print(
                    f"      Format : {image_format}"
                )

                print(
                    f"      Size   : {width} x {height}"
                )

                print(
                    f"      Mode   : {mode}"
                )

            else:

                invalid_images += 1

                print(
                    f"  ✗ {image_path.name}"
                )

                print(
                    f"      ERROR: {error}"
                )

    # =================================================
    # SUMMARY
    # =================================================

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    for class_name in CLASS_DIRECTORIES:

        count = class_counts[class_name]

        print(
            f"{class_name:<18}: {count}"
        )

    print("-" * 70)

    print(
        f"{'Total images':<18}: {total_images}"
    )

    print(
        f"{'Valid images':<18}: {valid_images}"
    )

    print(
        f"{'Invalid images':<18}: {invalid_images}"
    )

    # =================================================
    # DUPLICATE CHECK
    # =================================================

    print()
    print("=" * 70)
    print("DUPLICATE CHECK")
    print("=" * 70)

    if duplicate_names:

        print(
            "WARNING: Duplicate filenames detected:"
        )

        for name in sorted(
            set(duplicate_names)
        ):

            print(
                f"  - {name}"
            )

    else:

        print(
            "✓ No duplicate filenames detected."
        )

    # =================================================
    # CLASS BALANCE
    # =================================================

    print()
    print("=" * 70)
    print("CLASS BALANCE")
    print("=" * 70)

    training_classes = [
        "Fertile",
        "Infertile",
        "Dead-in-Shell",
    ]

    ready_for_training = True

    for class_name in training_classes:

        count = class_counts[class_name]

        if count == 0:

            print(
                f"✗ {class_name}: MISSING"
            )

            ready_for_training = False

        elif count < MIN_IMAGES_PER_CLASS:

            print(
                f"⚠ {class_name}: "
                f"{count} image(s) "
                f"(recommended minimum: "
                f"{MIN_IMAGES_PER_CLASS})"
            )

            ready_for_training = False

        else:

            print(
                f"✓ {class_name}: "
                f"{count} image(s)"
            )

    # =================================================
    # UNKNOWN IMAGES
    # =================================================

    unknown_count = class_counts["Unknown"]

    print()
    print("=" * 70)
    print("UNKNOWN IMAGES")
    print("=" * 70)

    if unknown_count:

        print(
            f"{unknown_count} image(s) are currently "
            f"unclassified."
        )

        print()
        print(
            "These images will NOT be used for supervised "
            "training until their actual class is known."
        )

    else:

        print(
            "No unknown images."
        )

    # =================================================
    # TRAINING READINESS
    # =================================================

    print()
    print("=" * 70)
    print("TRAINING READINESS")
    print("=" * 70)

    if invalid_images > 0:

        ready_for_training = False

        print(
            "✗ Invalid images must be removed or repaired."
        )

    if ready_for_training:

        print(
            "✓ Dataset meets the basic requirements "
            "for training."
        )

    else:

        print(
            "✗ Dataset is NOT ready for reliable "
            "MobileNetV2 training."
        )

        print()
        print(
            "Recommended action:"
        )

        print(
            "1. Add more correctly labelled images."
        )

        print(
            "2. Make sure all three classes are represented."
        )

        print(
            "3. Remove or repair invalid images."
        )

        print(
            "4. Re-run this validation script."
        )

    # =================================================
    # FINAL INFORMATION
    # =================================================

    print()
    print("=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)

    print()


# =====================================================
# PROGRAM ENTRY
# =====================================================

if __name__ == "__main__":

    validate_dataset()