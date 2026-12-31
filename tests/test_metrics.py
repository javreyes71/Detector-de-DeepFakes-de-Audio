"""Unit tests for evaluation metrics."""

import numpy as np

from src.metrics import compute_classification_metrics, compute_eer


def test_perfect_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_probs = np.array([0.05, 0.1, 0.9, 0.95])
    metrics = compute_classification_metrics(y_true, y_probs)
    assert metrics["accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["eer"] == 0.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]


def test_eer_single_class_returns_nan() -> None:
    y_true = np.array([0, 0, 0])
    y_probs = np.array([0.1, 0.2, 0.3])
    assert np.isnan(compute_eer(y_true, y_probs))
