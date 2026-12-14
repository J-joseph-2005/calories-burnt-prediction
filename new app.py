"""Calories burnt prediction - bonus GUI for the ML project.

Run with:  streamlit run app.py

The app reads exercise.csv and calories.csv from the same folder as this file,
trains the tuned XGBoost model once, caches it, and also keeps a copy in
model.joblib so later runs start instantly. If model.joblib is missing or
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

# Exact settings GridSearchCV picked in the XGBoost notebook
# (test RMSE ~1.26 kcal on the 3,000 held-out rows).
PARAMS = {
    "n_estimators": 1200,
    "max_depth": 3,
    "learning_rate": 0.1,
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

# ---------------------------------------------------------------------------
# Look and feel: colours + background.
# Everything below is CSS injected into the page, so the app keeps working
# even if a future Streamlit version changes a class name (it just falls back
# to the default look).
# ---------------------------------------------------------------------------
CSS = """
<style>
/* ---------- background ---------- */
.stApp {
    background:
        radial-gradient(circle at 10% 6%, rgba(255, 173, 79, 0.55), transparent 42%),
        radial-gradient(circle at 90% 10%, rgba(255, 105, 140, 0.45), transparent 42%),
        radial-gradient(circle at 50% 102%, rgba(129, 108, 255, 0.40), transparent 55%),
        linear-gradient(135deg, #fff8f0 0%, #ffeede 45%, #ffe2ec 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppViewContainer"] > section > div.block-container {
    max-width: 820px;
    padding-top: 2.0rem;
    padding-bottom: 3rem;
}

/* ---------- headings ---------- */
h1 {
    background: linear-gradient(90deg, #ff6b35 0%, #f7418f 55%, #7b2ff7 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}
[data-testid="stMarkdownContainer"] p { color: #4a3b35; }

/* ---------- the form card ---------- */
[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 22px;
    padding: 1.6rem 1.6rem 1.2rem 1.6rem;
    box-shadow: 0 18px 40px rgba(120, 60, 90, 0.14);
    backdrop-filter: blur(6px);
}

/* ---------- inputs ---------- */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border-radius: 12px !important;
    border: 1px solid #ffd6c2 !important;
}
[data-testid="stNumberInput"] input:focus {
    border-color: #ff6b35 !important;
    box-shadow: 0 0 0 3px rgba(255, 107, 53, 0.18) !important;
}
label, [data-testid="stWidgetLabel"] p {
    color: #6b4a3f !important;
    font-weight: 600 !important;
}

/* ---------- the predict button ---------- */
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #ff6b35 0%, #f7418f 100%);
    color: #ffffff;
    border: none;
    border-radius: 14px;
    padding: 0.65rem 1.4rem;
    font-weight: 700;
    font-size: 1rem;
    box-shadow: 0 10px 24px rgba(247, 65, 143, 0.32);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 30px rgba(247, 65, 143, 0.42);
    color: #ffffff;
}

/* ---------- the result card ---------- */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff 0%, #fff4ec 100%);
    border-left: 6px solid #ff6b35;
    border-radius: 18px;
    padding: 1.1rem 1.3rem;
    box-shadow: 0 16px 34px rgba(120, 60, 90, 0.16);
}
[data-testid="stMetricLabel"] p { color: #8a6a5e !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] {
    color: #e8590c !important;
    font-weight: 800 !important;
}
[data-testid="stCaptionContainer"] p { color: #7a6258 !important; }
</style>
"""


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
    joblib.dump({"model": model, "test_rmse": test_rmse}, MODEL_FILE)
    return model, test_rmse


@st.cache_resource(show_spinner="Loading the model (first run trains it, about a few seconds)...")
def get_model():
    """Reuse the saved model when it is there, otherwise train and save it."""
    if os.path.isfile(MODEL_FILE):
        try:
            saved = joblib.load(MODEL_FILE)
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
    st.set_page_config(page_title="Calories Burnt Prediction", page_icon="🔥", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)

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
