"""Shared data loading, cleaning and splitting.

Rules that protect us from data leakage:
  * The raw CSV files are never modified.
  * Only *deterministic* steps (merge, drop ID, encode Gender) happen here.
  * Anything that LEARNS from data (scaling, outlier limits) is a transformer
    that must be placed INSIDE a sklearn Pipeline, so it is fitted on training
    folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

from src.utils import (
    CALORIES_CSV, EXERCISE_CSV, ID_COL, TARGET, RANDOM_STATE, TEST_SIZE,
)


# --------------------------------------------------------------------------
# 1) Loading + merging
# --------------------------------------------------------------------------
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two raw files exactly as they are."""
    exercise = pd.read_csv(EXERCISE_CSV)
    calories = pd.read_csv(CALORIES_CSV)
    return exercise, calories


def load_merged() -> pd.DataFrame:
    """Merge exercise + calories on User_ID.

    `validate="one_to_one"` makes pandas raise an error if any User_ID is
    duplicated in either file, so a bad merge cannot pass silently.
    """
    exercise, calories = load_raw()
    merged = exercise.merge(calories, on=ID_COL, how="inner", validate="one_to_one")
    assert len(merged) == len(exercise) == len(calories), "Row count changed after merge!"
    return merged


# --------------------------------------------------------------------------
# 2) Cleaning (deterministic only)
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the merged data.

    * drops exact duplicate rows (all columns, including User_ID);
    * drops rows with a missing value (the audit found none; kept for safety);
    * does NOT drop outliers (they are valid physiological values, see EDA).
    """
    out = df.copy()
    out = out.drop_duplicates()
    out = out.dropna()
    return out.reset_index(drop=True)


def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Gender -> Gender_male (male=1, female=0). Fixed mapping, no learning."""
    out = df.copy()
    out["Gender_male"] = (out["Gender"].str.lower() == "male").astype(int)
    return out.drop(columns=["Gender"])


# --------------------------------------------------------------------------
# 3) Shared model-ready data + the ONE shared split
# --------------------------------------------------------------------------
def get_features_target() -> tuple[pd.DataFrame, pd.Series]:
    """Full model-ready X and y: merged -> cleaned -> encoded -> ID removed."""
    df = encode_gender(clean(load_merged()))
    y = df[TARGET]
    X = df.drop(columns=[TARGET, ID_COL])  # target and identifier never enter X
    return X, y


def get_train_test_split():
    """The ONE split every member must use: 80/20, random_state=42.

    Returns X_train, X_test, y_train, y_test (pandas objects).
    The test set must only be used for the final evaluation.
    """
    X, y = get_features_target()
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------
# 4) Learned transformer (use inside a Pipeline only)
# --------------------------------------------------------------------------
class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap (winsorize) values outside [Q1 - k*IQR, Q3 + k*IQR].

    Limits are learned in fit() from the training data only, so using it inside
    a Pipeline / GridSearchCV is leakage-free. Used for the outlier experiment
    in the EDA notebook; the default project pipelines do not use it.
    """

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)


# --------------------------------------------------------------------------
# 5) Data-quality report (used by the EDA notebook)
# --------------------------------------------------------------------------
def audit_report(df: pd.DataFrame) -> dict:
    """Small dictionary of data-quality facts, computed from the data itself."""
    num = df.select_dtypes("number").drop(columns=[ID_COL], errors="ignore")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    outliers = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum()
    return {
        "shape": df.shape,
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows_full": int(df.duplicated().sum()),
        "duplicate_ids": int(df[ID_COL].duplicated().sum()),
        "duplicate_rows_ignoring_id": int(df.drop(columns=[ID_COL]).duplicated().sum()),
        "iqr_outliers": outliers.to_dict(),
    }
