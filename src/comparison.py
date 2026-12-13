"""Combine all model results, pick the final model, and draw comparison charts.

Selection rule (no test-set peeking):
    the final model is the one with the lowest cross-validated RMSE ("CV RMSE",
    computed on the TRAINING set only). Test metrics are the final report.
"""
from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation import RESULTS_CSV
from src.preprocessing import get_train_test_split
from src.utils import FIGURES_DIR, MODELS_DIR, ensure_dirs

# model name in results.csv -> saved file in models/
MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Polynomial Regression": "polynomial_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "KNN": "knn_pipeline.joblib",
    "SVR": "svr_pipeline.joblib",
    "Neural Network (MLP)": "mlp_pipeline.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost_model.joblib",
}


def load_results() -> pd.DataFrame:
    """Read results/model_results.csv (written by the notebooks)."""
    return pd.read_csv(RESULTS_CSV)


def ranked_table(results: pd.DataFrame) -> pd.DataFrame:
    """Results sorted by CV RMSE (best first) with the columns used in the report."""
    cols = ["Model", "Group", "Best Parameters", "CV RMSE", "MSE", "RMSE", "MAE", "R2",
            "Train RMSE", "Train R2"]
    return results[cols].sort_values("CV RMSE").reset_index(drop=True)


def comparison_charts(results: pd.DataFrame) -> None:
    """Bar charts of test RMSE (log scale) and R2, and the train/test RMSE gap."""
    ensure_dirs()
    df = results.sort_values("RMSE")
    colors = df["Group"].map({"Course": "#1f77b4", "Additional": "#2ca02c", "Bonus B1": "#ff7f0e"}).fillna("#7f7f7f")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].barh(df["Model"], df["RMSE"], color=colors)
    ax[0].set_xscale("log")
    ax[0].invert_yaxis()
    ax[0].set(title="Test RMSE by model (lower is better, log scale)", xlabel="RMSE (calories)", ylabel="Model")
    for y, v in enumerate(df["RMSE"]):
        ax[0].text(v * 1.05, y, f"{v:.2f}", va="center", fontsize=9)

    ax[1].barh(df["Model"], df["R2"], color=colors)
    ax[1].set_xlim(df["R2"].min() - 0.004, 1.0075)
    ax[1].invert_yaxis()
    ax[1].set(title="Test R2 by model (higher is better)", xlabel="R2", ylabel="Model")
    for y, v in enumerate(df["R2"]):
        ax[1].text(v + 0.0004, y, f"{v:.4f}", va="center", ha="left", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#1f77b4", "#2ca02c", "#ff7f0e")]
    fig.legend(handles, ["Course model", "Additional model (accepted)", "Bonus B1"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES_DIR / "comparison_rmse_r2.png", dpi=150)
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 5))
    d = results.sort_values("RMSE")
    y = range(len(d))
    ax.barh([i - 0.2 for i in y], d["Train RMSE"], height=0.4, label="Train RMSE", color="#9ecae1")
    ax.barh([i + 0.2 for i in y], d["RMSE"], height=0.4, label="Test RMSE", color="#3182bd")
    ax.set_yticks(list(y))
    ax.set_yticklabels(d["Model"])
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set(title="Train vs test RMSE (overfitting check, log scale)", xlabel="RMSE (calories)", ylabel="Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "comparison_train_vs_test.png", dpi=150)
    plt.show()


def select_and_save_best(results: pd.DataFrame) -> dict:
    """Pick the lowest CV RMSE model and save it as models/best_model.joblib + metadata.

    The metadata (feature names, training ranges) is used by the Streamlit app to
    validate user input.
    """
    ensure_dirs()
    best = results.sort_values("CV RMSE").iloc[0]
    model = joblib.load(MODELS_DIR / MODEL_FILES[best["Model"]])
    joblib.dump(model, MODELS_DIR / "best_model.joblib", compress=3)

    X_train, _, y_train, _ = get_train_test_split()
    meta = {
        "model_name": best["Model"],
        "best_parameters": json.loads(best["Best Parameters"]),
        "cv_rmse": float(best["CV RMSE"]),
        "test_rmse": float(best["RMSE"]),
        "test_mae": float(best["MAE"]),
        "test_r2": float(best["R2"]),
        "features": list(X_train.columns),
        "feature_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in X_train.columns},
        "target_range": [float(y_train.min()), float(y_train.max())],
    }
    (MODELS_DIR / "best_model_info.json").write_text(json.dumps(meta, indent=2))
    return meta
