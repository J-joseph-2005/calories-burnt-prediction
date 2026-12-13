"""Shared evaluation helpers: every member reports metrics the same way.

Typical use inside a model notebook (after tuning on TRAIN only):

    from src.evaluation import evaluate_model, save_result, cv_rmse
    metrics = evaluate_model(best_pipeline, X_train, y_train, X_test, y_test)
    metrics["CV RMSE"] = cv_rmse(search)           # or cv_rmse(model, X_train, y_train)
    save_result("KNN", best_params, metrics, group="Additional")

Model selection uses "CV RMSE" (computed on the training set only).
The test-set numbers are the final, untouched evaluation.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

from src.utils import RESULTS_DIR, ensure_dirs, get_cv

RESULTS_CSV = RESULTS_DIR / "model_results.csv"
RESULT_COLUMNS = [
    "Model", "Group", "Best Parameters", "CV RMSE", "Train RMSE", "Train R2",
    "MSE", "RMSE", "MAE", "R2",
]


def regression_metrics(y_true, y_pred) -> dict:
    """MSE, RMSE, MAE and R2 for one set of predictions."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(fitted_model, X_train, y_train, X_test, y_test) -> dict:
    """Metrics on test (final result) and train (to diagnose overfitting)."""
    test = regression_metrics(y_test, fitted_model.predict(X_test))
    train = regression_metrics(y_train, fitted_model.predict(X_train))
    return {**test, "Train RMSE": train["RMSE"], "Train R2": train["R2"]}


def cv_rmse(model_or_search, X_train=None, y_train=None) -> float:
    """Cross-validated RMSE on the TRAINING set (used to choose the final model).

    * A fitted GridSearchCV object -> its best_score_ (already CV RMSE).
    * Any other estimator -> 5-fold CV with the shared splitter.
    """
    if hasattr(model_or_search, "best_score_"):
        return float(-model_or_search.best_score_)
    scores = cross_val_score(model_or_search, X_train, y_train, cv=get_cv(),
                             scoring="neg_root_mean_squared_error")
    return float(-scores.mean())


def save_result(model_name: str, best_params: dict, metrics: dict, group: str = "") -> pd.DataFrame:
    """Add/replace one row in results/model_results.csv (one row per model).

    Rows come from real evaluation output only; nothing is typed by hand.
    """
    ensure_dirs()
    row = {
        "Model": model_name,
        "Group": group,
        "Best Parameters": json.dumps(best_params, default=str),
        **{k: metrics[k] for k in RESULT_COLUMNS if k in metrics},
    }
    if RESULTS_CSV.exists():
        table = pd.read_csv(RESULTS_CSV)
        table = table[table["Model"] != model_name]
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    else:
        table = pd.DataFrame([row])
    table = table.reindex(columns=RESULT_COLUMNS)
    table.to_csv(RESULTS_CSV, index=False)
    return table
