from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

ASSETS_DIR = PROJECT_ROOT / "assets"
DATABASE_DIR = PROJECT_ROOT / "database"
DATASET_DIR = PROJECT_ROOT / "dataset"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATABASE_FILE = DATABASE_DIR / "egg_analyzer.db"

DETECTOR_MODEL = MODELS_DIR / "egg_detector.keras"
CLASSIFIER_MODEL = MODELS_DIR / "fertility_classifier.keras"

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Fertile",
    "Infertile",
    "Dead-in-Shell"
]