"""Các hàm hỗ trợ phát hiện bất thường."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def detect_anomalies_isolation_forest(
    X, contamination: float = 0.05, random_state: int = 42
) -> np.ndarray:
    model = IsolationForest(contamination=contamination, random_state=random_state)
    return model.fit_predict(X)


def detect_anomalies_lof(
    X, n_neighbors: int = 20, contamination: float = 0.05
) -> np.ndarray:
    model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    return model.fit_predict(X)


def analyze_anomalous_bookings(
    df: pd.DataFrame, anomaly_labels: np.ndarray, label_col: str = "is_canceled"
) -> pd.DataFrame:
    out = df.copy()
    out["anomaly"] = anomaly_labels
    if label_col not in out.columns:
        return out.groupby("anomaly").size().reset_index(name="count")
    return (
        out.groupby("anomaly")[label_col]
        .agg(["mean", "count"])
        .rename(columns={"mean": f"{label_col}_rate", "count": "size"})
        .reset_index()
    )
