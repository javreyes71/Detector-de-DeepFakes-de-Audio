"""Evaluation metrics for binary audio deepfake detection."""

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) where False Positive Rate == False Negative Rate."""
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    if len(np.unique(y_true)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute accuracy, ROC-AUC, EER, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=float)
    y_pred = (y_probs > threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    eer = compute_eer(y_true, y_probs)

    if len(np.unique(y_true)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_true, y_probs))

    cm: List[List[int]] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "accuracy": acc,
        "roc_auc": auc,
        "eer": eer,
        "confusion_matrix": cm,
    }
