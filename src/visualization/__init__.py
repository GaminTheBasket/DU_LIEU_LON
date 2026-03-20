"""Convenience imports for the visualization package."""

from .plots import (
    plot_cancellation_rate_by_feature,
    plot_correlation_matrix,
    plot_feature_distributions,
)

__all__ = [
    "plot_feature_distributions",
    "plot_correlation_matrix",
    "plot_cancellation_rate_by_feature",
]
