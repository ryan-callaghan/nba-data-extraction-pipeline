from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPSILON: Final[float] = 1e-15


def clip_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Clip probabilities away from 0 and 1 for stable metric calculations."""
    return np.clip(probabilities.astype(float), EPSILON, 1.0 - EPSILON)


def predictive_entropy(probabilities: np.ndarray) -> np.ndarray:
    """
    Compute binary predictive entropy from win probabilities.

    This is a probability-based uncertainty proxy for baseline models. It is not
    Bayesian posterior uncertainty.
    """
    clipped = clip_probabilities(probabilities)
    return -((clipped * np.log(clipped)) + ((1.0 - clipped) * np.log(1.0 - clipped)))


def confidence_from_probability(probabilities: np.ndarray) -> np.ndarray:
    """Map predicted win probability to a [0, 1] confidence proxy."""
    return np.abs(probabilities.astype(float) - 0.5) * 2.0


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute a simple equal-width expected calibration error."""
    clipped = clip_probabilities(y_prob)
    y_true = y_true.astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for index in range(n_bins):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]
        if index == n_bins - 1:
            mask = (clipped >= lower) & (clipped <= upper)
        else:
            mask = (clipped >= lower) & (clipped < upper)

        if not np.any(mask):
            continue

        accuracy = y_true[mask].mean()
        confidence = clipped[mask].mean()
        weight = float(mask.mean())
        ece += abs(accuracy - confidence) * weight

    return float(ece)


def build_calibration_frame(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Summarize calibration bins for optional reporting."""
    clipped = clip_probabilities(y_prob)
    y_true = y_true.astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []

    for index in range(n_bins):
        lower = float(bin_edges[index])
        upper = float(bin_edges[index + 1])
        if index == n_bins - 1:
            mask = (clipped >= lower) & (clipped <= upper)
        else:
            mask = (clipped >= lower) & (clipped < upper)

        if np.any(mask):
            rows.append(
                {
                    "bin_index": index,
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": int(mask.sum()),
                    "avg_pred_prob": float(clipped[mask].mean()),
                    "empirical_win_rate": float(y_true[mask].mean()),
                }
            )
        else:
            rows.append(
                {
                    "bin_index": index,
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": 0,
                    "avg_pred_prob": np.nan,
                    "empirical_win_rate": np.nan,
                }
            )

    return pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute the baseline model evaluation metrics used in Week 4."""
    clipped = clip_probabilities(y_prob)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, clipped)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ece_10_bin": float(expected_calibration_error(y_true, clipped, n_bins=10)),
    }
