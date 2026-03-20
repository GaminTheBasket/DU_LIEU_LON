"""Các tiện ích báo cáo cho kết quả đánh giá."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd


def generate_evaluation_report(results_dict: Dict[str, Dict[str, Any]], output_path: str) -> pd.DataFrame:
    df = pd.DataFrame(results_dict).T
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=True)
    return df


def save_model_comparison_plot(
    results_dict: Dict[str, Dict[str, Any]],
    output_path: str,
    metrics: list[str] | None = None,
) -> Path:
    df = pd.DataFrame(results_dict).T
    if metrics is None:
        metrics = [c for c in df.columns if c in {"accuracy", "f1", "pr_auc", "roc_auc"}]
    df = df[metrics]

    fig, ax = plt.subplots(figsize=(8, 5))
    df.plot.bar(ax=ax)
    ax.set_title("So sánh hiệu suất mô hình")
    ax.set_ylabel("Điểm số")
    ax.set_ylim(0, 1)
    fig.tight_layout()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file
