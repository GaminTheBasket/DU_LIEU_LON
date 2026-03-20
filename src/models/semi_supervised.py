"""Các hàm huấn luyện học bán giám sát."""

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier


def simulate_semi_supervised_data(
    X, y, labeled_fraction: float = 0.1, random_state: int = 42
) -> Tuple:
    """Trả về dataset hỗn hợp có nhãn/không nhãn.

    Các quan sát không nhãn được đánh dấu là -1, quy ước được sử dụng bởi
    SelfTrainingClassifier của sklearn.
    """

    X_labeled, X_unlabeled, y_labeled, y_unlabeled = train_test_split(
        X, y, train_size=labeled_fraction, stratify=y, random_state=random_state
    )
    y_unlabeled = np.full(shape=y_unlabeled.shape, fill_value=-1, dtype=int)
    return X_labeled, y_labeled, X_unlabeled, y_unlabeled


def train_self_training(
    X_labeled,
    y_labeled,
    X_unlabeled,
    y_unlabeled,
    base_estimator=None,
    threshold: float = 0.9,
    random_state: int = 42,
):
    """Huấn luyện SelfTrainingClassifier sử dụng dữ liệu bán giám sát."""

    if base_estimator is None:
        base_estimator = LogisticRegression(
            solver="liblinear", class_weight="balanced", random_state=random_state
        )

    # sklearn>=1.x uses `estimator` (not `base_estimator`) for SelfTrainingClassifier
    model = SelfTrainingClassifier(
        estimator=base_estimator, threshold=threshold, verbose=False
    )

    X_combined = np.vstack([X_labeled, X_unlabeled])
    y_combined = np.concatenate([y_labeled, y_unlabeled])

    model.fit(X_combined, y_combined)
    return model
