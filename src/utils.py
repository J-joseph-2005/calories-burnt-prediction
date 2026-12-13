"""Shared constants and paths for the Calories Burnt Prediction project.

Every notebook and script imports its paths and constants from here, so the
whole team uses the same split, the same random seed and the same folders.
All paths are relative to the project root (never hardcoded to one computer).
"""
from pathlib import Path
import sys

# Project root = the folder that contains "src/".
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT  # the CSV files live in the repo root (next to the notebooks)
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

EXERCISE_CSV = DATA_RAW / "exercise.csv"
CALORIES_CSV = DATA_RAW / "calories.csv"

# ---- Shared experimental settings (do NOT change per member) ----
RANDOM_STATE = 42      # one seed for everything
TEST_SIZE = 0.20       # 80/20 split
CV_FOLDS = 5           # folds used by every GridSearchCV
CV_SCORING = "neg_root_mean_squared_error"  # tuning metric (RMSE) for every model

# ---- Column names ----
ID_COL = "User_ID"
TARGET = "Calories"
CATEGORICAL = ["Gender"]
NUMERIC_FEATURES = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]


def get_cv():
    """The ONE cross-validation splitter used by every GridSearchCV.

    Same folds for every model => the CV scores are directly comparable.
    (Imported lazily so this file stays light.)
    """
    from sklearn.model_selection import KFold
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def ensure_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for d in (DATA_PROCESSED, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def add_project_root_to_path() -> None:
    """Make 'from src...' imports work when a notebook is run from notebooks/."""
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
