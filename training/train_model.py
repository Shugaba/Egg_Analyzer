"""
=========================================================
Egg Quality Assessment System
MobileNetV2 Training Pipeline
=========================================================

Classes:
    0 = Fertile
    1 = Infertile
    2 = Dead-in-Shell

This script performs:
    - Dataset validation
    - Train/validation split
    - Image augmentation
    - MobileNetV2 transfer learning
    - Class weighting
    - Model training
    - Fine tuning
    - Model evaluation
    - Model saving
"""

from pathlib import Path
import json
import shutil

import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "egg_classifier_mobilenetv2.keras"

CLASS_NAMES = [
    "Fertile",
    "Infertile",
    "Dead-in-Shell"
]

CLASS_FOLDERS = {
    "Fertile": DATASET_DIR / "fertile",
    "Infertile": DATASET_DIR / "infertile",
    "Dead-in-Shell": DATASET_DIR / "dead_in_shell"
}

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 8

VALIDATION_SPLIT = 0.20

SEED = 42

INITIAL_EPOCHS = 15

FINE_TUNE_EPOCHS = 15

MIN_IMAGES_PER_CLASS = 5


# =========================================================
# HEADER
# =========================================================

def print_header():

    print("=" * 60)
    print("EGG QUALITY ASSESSMENT SYSTEM")
    print("MobileNetV2 Training")
    print("=" * 60)

    print()

    print("TensorFlow version:", tf.__version__)

    print("Dataset:", DATASET_DIR)

    print("Model output:", MODEL_FILE)

    print()


# =========================================================
# DATASET VALIDATION
# =========================================================

def validate_dataset():

    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    if not DATASET_DIR.exists():

        print()
        print("ERROR: Dataset directory does not exist.")
        print()
        print("Expected:")
        print(DATASET_DIR)
        print()

        return False

    counts = {}

    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    for class_name, folder in CLASS_FOLDERS.items():

        if not folder.exists():

            print()
            print(f"ERROR: Missing class folder:")
            print(folder)

            return False

        images = [
            file
            for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in valid_extensions
        ]

        counts[class_name] = len(images)

        print(
            f"{class_name:<18}: "
            f"{len(images)} image(s)"
        )

    print()

    # -----------------------------------------------------
    # Check all classes
    # -----------------------------------------------------

    missing_classes = [
        name
        for name, count in counts.items()
        if count == 0
    ]

    if missing_classes:

        print("ERROR: Missing training data.")
        print()

        for name in missing_classes:
            print(
                f"  {name}: 0 images"
            )

        print()
        print(
            "A 3-class model requires images in "
            "all three classes."
        )

        print()
        print("Please add labeled images to:")

        for name in missing_classes:
            print(
                f"  {CLASS_FOLDERS[name]}"
            )

        print()

        return False

    # -----------------------------------------------------
    # Minimum image check
    # -----------------------------------------------------

    insufficient = [
        name
        for name, count in counts.items()
        if count < MIN_IMAGES_PER_CLASS
    ]

    if insufficient:

        print(
            "WARNING: Some classes contain very few images."
        )

        print()

        for name in insufficient:

            print(
                f"  {name}: {counts[name]} image(s)"
            )

        print()

        print(
            f"Recommended minimum for this prototype: "
            f"{MIN_IMAGES_PER_CLASS} images per class."
        )

        print()

        print(
            "Training will NOT continue with an "
            "insufficient dataset."
        )

        return False

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    total = sum(counts.values())

    print(
        f"Total labeled images : {total}"
    )

    print()

    print("Dataset validation passed.")

    print()

    return True


# =========================================================
# DATASET LOADING
# =========================================================

def load_datasets():

    print("=" * 60)
    print("LOADING DATASET")
    print("=" * 60)

    print()

    train_dataset = tf.keras.utils.image_dataset_from_directory(

        DATASET_DIR,

        labels="inferred",

        label_mode="int",

        class_names=[
            "fertile",
            "infertile",
            "dead_in_shell"
        ],

        validation_split=VALIDATION_SPLIT,

        subset="training",

        seed=SEED,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE

    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(

        DATASET_DIR,

        labels="inferred",

        label_mode="int",

        class_names=[
            "fertile",
            "infertile",
            "dead_in_shell"
        ],

        validation_split=VALIDATION_SPLIT,

        subset="validation",

        seed=SEED,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE

    )

    print()

    print(
        "Training batches:",
        tf.data.experimental.cardinality(
            train_dataset
        ).numpy()
    )

    print(
        "Validation batches:",
        tf.data.experimental.cardinality(
            validation_dataset
        ).numpy()
    )

    print()

    return train_dataset, validation_dataset


# =========================================================
# DATA AUGMENTATION
# =========================================================

def create_augmentation():

    return keras.Sequential(

        [

            layers.RandomFlip(
                "horizontal"
            ),

            layers.RandomRotation(
                0.08
            ),

            layers.RandomZoom(
                0.10
            ),

            layers.RandomContrast(
                0.10
            ),

        ],

        name="data_augmentation"

    )


# =========================================================
# CREATE MODEL
# =========================================================

def create_model():

    print("=" * 60)
    print("BUILDING MOBILENETV2 MODEL")
    print("=" * 60)

    print()

    base_model = MobileNetV2(

        input_shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        ),

        include_top=False,

        weights="imagenet"

    )

    # Freeze pretrained layers
    base_model.trainable = False

    augmentation = create_augmentation()

    inputs = keras.Input(
        shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        ),
        name="egg_image"
    )

    x = augmentation(inputs)

    x = layers.Lambda(
        preprocess_input,
        name="mobilenet_preprocessing"
    )(x)

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(
        0.30
    )(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.20
    )(x)

    outputs = layers.Dense(
        3,
        activation="softmax",
        name="classification"
    )(x)

    model = keras.Model(
        inputs,
        outputs,
        name="EggQualityMobileNetV2"
    )

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=0.0001
        ),

        loss=keras.losses.SparseCategoricalCrossentropy(),

        metrics=[
            "accuracy"
        ]

    )

    print()

    model.summary()

    print()

    return model, base_model


# =========================================================
# CALLBACKS
# =========================================================

def create_callbacks():

    return [

        keras.callbacks.ModelCheckpoint(

            filepath=str(MODEL_FILE),

            monitor="val_accuracy",

            save_best_only=True,

            mode="max",

            verbose=1

        ),

        keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=5,

            restore_best_weights=True,

            verbose=1

        ),

        keras.callbacks.ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.5,

            patience=2,

            min_lr=1e-7,

            verbose=1

        )

    ]


# =========================================================
# TRAINING
# =========================================================

def train_model():

    train_dataset, validation_dataset = load_datasets()

    model, base_model = create_model()

    callbacks = create_callbacks()

    print("=" * 60)
    print("PHASE 1: TRANSFER LEARNING")
    print("=" * 60)

    print()

    history_initial = model.fit(

        train_dataset,

        validation_data=validation_dataset,

        epochs=INITIAL_EPOCHS,

        callbacks=callbacks

    )

    # =====================================================
    # FINE TUNING
    # =====================================================

    print()
    print("=" * 60)
    print("PHASE 2: FINE TUNING")
    print("=" * 60)

    print()

    base_model.trainable = True

    # Freeze most MobileNetV2 layers
    fine_tune_from = 100

    for layer in base_model.layers[
        :fine_tune_from
    ]:

        layer.trainable = False

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=1e-5
        ),

        loss=keras.losses.SparseCategoricalCrossentropy(),

        metrics=[
            "accuracy"
        ]

    )

    total_epochs = (
        INITIAL_EPOCHS
        + FINE_TUNE_EPOCHS
    )

    history_fine = model.fit(

        train_dataset,

        validation_data=validation_dataset,

        epochs=total_epochs,

        initial_epoch=INITIAL_EPOCHS,

        callbacks=callbacks

    )

    return model


# =========================================================
# EVALUATION
# =========================================================

def evaluate_model(
    model,
    validation_dataset
):

    print()
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print()

    loss, accuracy = model.evaluate(
        validation_dataset,
        verbose=1
    )

    print()

    print(
        f"Validation Loss     : {loss:.4f}"
    )

    print(
        f"Validation Accuracy : {accuracy * 100:.2f}%"
    )

    print()


# =========================================================
# SAVE CLASS INFORMATION
# =========================================================

def save_class_information():

    class_file = MODEL_DIR / "class_names.json"

    data = {

        "classes": CLASS_NAMES,

        "class_indices": {

            "Fertile": 0,

            "Infertile": 1,

            "Dead-in-Shell": 2

        }

    }

    with open(
        class_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )

    print(
        f"Class information saved to:"
    )

    print(class_file)

    print()


# =========================================================
# MAIN
# =========================================================

def main():

    print_header()

    # -----------------------------------------------------
    # Validate
    # -----------------------------------------------------

    if not validate_dataset():

        print("=" * 60)
        print("TRAINING STOPPED")
        print("=" * 60)

        return

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    train_dataset, validation_dataset = load_datasets()

    # -----------------------------------------------------
    # Create model
    # -----------------------------------------------------

    model, base_model = create_model()

    callbacks = create_callbacks()

    # -----------------------------------------------------
    # Phase 1
    # -----------------------------------------------------

    print("=" * 60)
    print("PHASE 1: TRANSFER LEARNING")
    print("=" * 60)

    print()

    model.fit(

        train_dataset,

        validation_data=validation_dataset,

        epochs=INITIAL_EPOCHS,

        callbacks=callbacks

    )

    # -----------------------------------------------------
    # Phase 2
    # -----------------------------------------------------

    print()
    print("=" * 60)
    print("PHASE 2: FINE TUNING")
    print("=" * 60)

    print()

    base_model.trainable = True

    fine_tune_from = 100

    for layer in base_model.layers[
        :fine_tune_from
    ]:

        layer.trainable = False

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=1e-5
        ),

        loss=keras.losses.SparseCategoricalCrossentropy(),

        metrics=[
            "accuracy"
        ]

    )

    model.fit(

        train_dataset,

        validation_data=validation_dataset,

        epochs=(
            INITIAL_EPOCHS
            + FINE_TUNE_EPOCHS
        ),

        initial_epoch=INITIAL_EPOCHS,

        callbacks=callbacks

    )

    # -----------------------------------------------------
    # Load best model
    # -----------------------------------------------------

    if MODEL_FILE.exists():

        print()
        print(
            "Loading best saved model..."
        )

        model = keras.models.load_model(
            MODEL_FILE
        )

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    evaluate_model(
        model,
        validation_dataset
    )

    # -----------------------------------------------------
    # Save class information
    # -----------------------------------------------------

    save_class_information()

    # -----------------------------------------------------
    # Final
    # -----------------------------------------------------

    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print()

    print(
        "Model saved to:"
    )

    print(
        MODEL_FILE
    )

    print()

    print(
        "Classes:"
    )

    for index, name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"  {index}: {name}"
        )

    print()

    print(
        "The trained model is now ready "
        "for predictor integration."
    )

    print()


if __name__ == "__main__":

    main()