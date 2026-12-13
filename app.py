"""Calories burnt prediction - bonus GUI for the ML project.

Run with:  streamlit run app.py

The app reads exercise.csv and calories.csv from the same folder as this file,
trains the tuned XGBoost model once and keeps a copy in model.joblib so later
runs start instantly (it is retrained if the settings in PARAMS change). If model.joblib is missing or
unreadable, the model is trained on the first run.
"""

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
EXERCISE_FILE = os.path.join(HERE, "exercise.csv")
CALORIES_FILE = os.path.join(HERE, "calories.csv")
MODEL_FILE = os.path.join(HERE, "model.joblib")

# Model inputs, in the same order the notebook used.
FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]

# Exact settings GridSearchCV picked in Cal_XGBOOST.ipynb
# (test RMSE ~1.20 kcal on the 3,000 held-out rows).
PARAMS = {
    "n_estimators": 1200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "random_state": 42,
}

# Numeric inputs: column, label, step, format, integer widget.
NUMERIC_FIELDS = [
    ("Age", "Age (years)", 1, "%d", True),
    ("Height", "Height (cm)", 1.0, "%.1f", False),
    ("Weight", "Weight (kg)", 1.0, "%.1f", False),
    ("Duration", "Workout duration (min)", 1.0, "%.1f", False),
    ("Heart_Rate", "Heart rate (bpm)", 1.0, "%.1f", False),
    ("Body_Temp", "Body temperature (°C)", 0.1, "%.1f", False),
]


@st.cache_data
def load_data():
    """Load the two CSVs, join them one to one on User_ID, and encode Gender."""
    missing = [p for p in (EXERCISE_FILE, CALORIES_FILE) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            "Missing data file(s): "
            + ", ".join(os.path.basename(p) for p in missing)
            + f". Put exercise.csv and calories.csv next to app.py (looked in {HERE})."
        )

    exercise = pd.read_csv(EXERCISE_FILE)
    calories = pd.read_csv(CALORIES_FILE)
    df = exercise.merge(calories, on="User_ID", how="inner", sort=False, validate="one_to_one")

    # Same encoding as the notebooks: male = 1, female = 0.
    df["Gender"] = df["Gender"].astype("string").str.strip().str.lower().map({"male": 1, "female": 0})
    if df["Gender"].isna().any():
        raise ValueError("Gender must be male or female in exercise.csv.")
    return df


def train_model(df):
    """Fit the tuned XGBoost model and score it on the same 80/20 split as the notebook."""
    X, y = df[FEATURES], df["Calories"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(**PARAMS)
    model.fit(X_train, y_train)

    test_rmse = float(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
    joblib.dump({"model": model, "test_rmse": test_rmse, "params": PARAMS}, MODEL_FILE)
    return model, test_rmse


@st.cache_resource(show_spinner="Loading the model (first run trains it, about a few seconds)...")
def get_model():
    """Reuse the saved model when it is there, otherwise train and save it."""
    if os.path.isfile(MODEL_FILE):
        try:
            saved = joblib.load(MODEL_FILE)
            if saved.get("params") != PARAMS:   # saved with other settings: retrain
                raise ValueError("stale model file")
            return saved["model"], float(saved["test_rmse"])
        except Exception:
            pass  # unreadable or older file: fall through and retrain
    return train_model(load_data())


def numeric_input(df, column, label, step, fmt, integer):
    """One number input, bounded by the real data and defaulting near the mean."""
    low, high, mean = df[column].min(), df[column].max(), df[column].mean()
    if integer:
        low, high, mean = int(low), int(high), int(round(mean))
    else:
        low, high, mean = float(low), float(high), round(float(mean), 1)
    return st.number_input(label, min_value=low, max_value=high, value=mean, step=step, format=fmt)


def main():
    st.set_page_config(page_title="Calories Burnt Prediction", page_icon="🔥")
    st.title("Calories Burnt Prediction")
    st.write("Fill in one workout and the tuned XGBoost model estimates the calories burnt.")

    try:
        df = load_data()
    except (FileNotFoundError, ValueError) as err:
        st.error(str(err))
        st.stop()

    model, test_rmse = get_model()

    with st.form("workout"):
        gender = st.selectbox("Gender", ["male", "female"])
        values = {col: numeric_input(df, col, label, step, fmt, integer)
                  for col, label, step, fmt, integer in NUMERIC_FIELDS}
        submitted = st.form_submit_button("Predict calories")

    if submitted:
        # Gender encoded exactly as in the notebooks: male = 1, female = 0.
        row = {"Gender": 1 if gender == "male" else 0, **values}
        prediction = model.predict(pd.DataFrame([row], columns=FEATURES))[0]

        st.metric("Predicted calories burnt", f"{prediction:,.1f} kcal")
        st.caption(
            f"Model: XGBoost regressor tuned with GridSearchCV "
            f"(n_estimators={PARAMS['n_estimators']}, max_depth={PARAMS['max_depth']}, "
            f"learning_rate={PARAMS['learning_rate']}), trained on the raw features. "
            f"Test RMSE: {test_rmse:.2f} kcal on the 3,000 held-out rows it never saw."
        )


if __name__ == "__main__":
    main()
