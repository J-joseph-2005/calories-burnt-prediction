"""Shared plotting helpers so every model gets the same diagnostic charts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.utils import FIGURES_DIR, ensure_dirs


def _save(fig, name: str) -> None:
    ensure_dirs()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)


def actual_vs_predicted(y_true, y_pred, model_label: str, file_prefix: str) -> None:
    """Scatter of actual vs predicted calories with the ideal y = x line."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.35, color="#2a7ab0")
    lim = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    ax.plot(lim, lim, "r--", lw=1.2, label="Perfect prediction (y = x)")
    ax.set(title=f"{model_label}: actual vs predicted (test set)",
           xlabel="Actual calories", ylabel="Predicted calories")
    ax.legend()
    _save(fig, f"{file_prefix}_actual_vs_predicted.png")
    plt.show()


def residual_plots(y_true, y_pred, model_label: str, file_prefix: str) -> None:
    """Residuals vs predicted (pattern check) and residual histogram (normality/bias)."""
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(y_pred, resid, s=6, alpha=0.35, color="#d95f02")
    ax[0].axhline(0, color="k", lw=1)
    ax[0].set(title=f"{model_label}: residuals vs predicted",
              xlabel="Predicted calories", ylabel="Residual (actual - predicted)")
    sns.histplot(resid, bins=50, kde=True, ax=ax[1], color="#4c9f70")
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set(title=f"{model_label}: residual distribution",
              xlabel="Residual (actual - predicted)", ylabel="Number of users")
    _save(fig, f"{file_prefix}_residuals.png")
    plt.show()
    print(f"Residual mean: {resid.mean():.3f} | std: {resid.std():.3f} | "
          f"min: {resid.min():.2f} | max: {resid.max():.2f}")
