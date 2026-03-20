"""Các hàm hỗ trợ phân cụm."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def perform_kmeans_clustering(
    X, n_clusters: int = 3, random_state: int = 42
) -> Tuple[np.ndarray, float]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels) if len(set(labels)) > 1 else -1.0
    return labels, score


def analyze_clusters(
    df: pd.DataFrame, cluster_labels: np.ndarray, label_col: str = "is_canceled"
) -> pd.DataFrame:
    out = df.copy()
    out["cluster"] = cluster_labels
    if label_col not in out.columns:
        return out.groupby("cluster").size().reset_index(name="count")
    return (
        out.groupby("cluster")[label_col]
        .agg(["mean", "count"])
        .rename(columns={"mean": f"{label_col}_rate", "count": "size"})
        .reset_index()
    )
