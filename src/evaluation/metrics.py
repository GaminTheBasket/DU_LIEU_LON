"""Các metrics đánh giá cho phân loại."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    auc,
)


def calculate_f1_score(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, zero_division=0)


def calculate_pr_auc(y_true, y_proba) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return auc(recall, precision)


def calculate_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def calculate_classification_report(y_true, y_pred):
    return classification_report(y_true, y_pred, zero_division=0)


def evaluate_model_comprehensive(
    y_true, y_pred, y_proba=None
) -> Dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": calculate_f1_score(y_true, y_pred),
    }
    if y_proba is not None:
        try:
            metrics["pr_auc"] = calculate_pr_auc(y_true, y_proba)
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except Exception:
            metrics["pr_auc"] = float("nan")
            metrics["roc_auc"] = float("nan")
    return metrics
