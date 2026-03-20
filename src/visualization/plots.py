"""Các hàm hỗ trợ trực quan hóa cho phân tích khám phá."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import seaborn as sns


def plot_feature_distributions(
    df, features: List[str], output_path: Optional[str] = None
):
    n = len(features)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 4 * nrows))
    axes = axes.flatten()

    for i, feature in enumerate(features):
        sns.histplot(df[feature].dropna(), ax=axes[i], kde=False)
        axes[i].set_title(f"Phân phối của {feature}")

    for ax in axes[n:]:
        ax.axis("off")

    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_correlation_matrix(df, output_path: Optional[str] = None):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Ma trận tương quan")
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig


def plot_cancellation_rate_by_feature(
    df, feature: str, output_path: Optional[str] = None
):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=feature, y="is_canceled", data=df, ax=ax)
    ax.set_title(f"Tỷ lệ hủy theo {feature}")
    ax.set_ylabel("Tỷ lệ hủy")
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
    return fig
