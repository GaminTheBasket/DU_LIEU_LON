"""Các hàm huấn luyện học có giám sát.

Module này cung cấp các wrapper tiện lợi cho các bộ phân loại phổ biến và
trả về dự đoán + các metrics cơ bản để đánh giá downstream.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, auc

try:
    from xgboost import XGBClassifier  # type: ignore
except ImportError:  # pragma: no cover
    XGBClassifier = None  # type: ignore


def _calculate_proba(model: Any, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if np.ptp(scores) == 0:
            return np.zeros(len(scores))
        return (scores - scores.min()) / (scores.max() - scores.min())
    return np.zeros(len(X))


def _calculate_pr_auc(y_true, y_proba) -> float:
    """
    Compute PR-AUC correctly.

    precision_recall_curve returns (precision, recall, thresholds).
    For AUC we need x=recall (monotonic), y=precision.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return auc(recall, precision)


def train_random_forest(
    X_train,
    y_train,
    X_test,
    y_test,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Dict[str, Any]:
    model = RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced", random_state=random_state
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = _calculate_proba(model, X_test)
    return {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "pr_auc": _calculate_pr_auc(y_test, y_proba),
        },
    }


def train_logistic_regression(
    X_train,
    y_train,
    X_test,
    y_test,
    random_state: int = 42,
    max_iter: int = 1000,
) -> Dict[str, Any]:
    model = LogisticRegression(
        solver="liblinear", class_weight="balanced", random_state=random_state, max_iter=max_iter
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = _calculate_proba(model, X_test)
    return {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "pr_auc": _calculate_pr_auc(y_test, y_proba),
        },
    }


def train_xgboost(
    X_train,
    y_train,
    X_test,
    y_test,
    random_state: int = 42,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
) -> Dict[str, Any]:
    if XGBClassifier is None:
        raise ImportError(
            "xgboost chưa được cài đặt. Cài đặt bằng `pip install xgboost` để sử dụng mô hình XGBoost."
        )

    model = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        scale_pos_weight=1.0,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = _calculate_proba(model, X_test)
    return {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "pr_auc": _calculate_pr_auc(y_test, y_proba),
        },
    }
