"""Métricas de reconstrução, calculadas em API (após desfazer a normalização)."""

from __future__ import annotations

import numpy as np


def reconstruction_metrics(true_api: np.ndarray, pred_api: np.ndarray) -> dict[str, float]:
    """MAE, RMSE e R² sobre todos os pontos de todas as janelas."""
    err = pred_api - true_api
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((true_api - true_api.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def per_window_rmse(true_api: np.ndarray, pred_api: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((pred_api - true_api) ** 2, axis=1))
